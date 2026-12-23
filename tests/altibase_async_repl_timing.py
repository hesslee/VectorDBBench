#!/usr/bin/env python3
"""
Altibase ASYNC (lazy) replication timing test, driven through VectorDBBench.

Lazy replication is Altibase's DEFAULT mode (plain ``CREATE REPLICATION``, no
``EAGER``): the master COMMIT returns immediately and the sender ships the
changes to the slave asynchronously. This test measures how quickly a batch of
vectors, inserted through VectorDBBench's Altibase client, propagates to the
slave.

Each cycle:
  1. insert ``ROWS`` (default 1000) vectors into the master with a SINGLE thread
     (one ``insert_embeddings`` call -> one commit), and
  2. after the insert completes, poll the slave's row count every 0.001 s (fine
     enough to see the true few-ms async lag; a coarser LR_POLL just quantizes
     the reported replicate time) until all of this cycle's rows have replicated.

Repeat ``CYCLES`` (default 10) times and print a report with each cycle's elapsed
times (insert / replicate / total) and the averages.

The table accumulates across cycles (ids are disjoint per cycle), so cycle N's
completion is slave_count == N*ROWS. One-way replication (master s1 -> slave s2)
on its own object/table (REPVECLAZY / VDB_LAZY_T) so it coexists with any other
replications.

The two nodes may be two instances on this machine (the default; they reach each
other through the loopback address 127.0.0.4) or one instance on each of two
machines / containers.

Prerequisites: two running Altibase instances + the ODBC driver + pyodbc. The
script sets the replication up itself. Standalone; run:
  python tests/altibase_async_repl_timing.py
Env overrides: LR_ROWS (1000), LR_CYCLES (10), LR_DIM (128), LR_POLL (0.001),
  ALTIBASE_MASTER_HOST (127.0.0.1) / ALTIBASE_STANDBY_HOST (127.0.0.1)
        where this script connects to each node. Leave both unset when the two
        instances run on this machine; set them to run on two machines (or two
        containers), one node each.
  ALTIBASE_MASTER_REPL_HOST / ALTIBASE_STANDBY_REPL_HOST
        the address the OTHER node uses to reach that node for replication
        (default: the node's host above). Only needed when it differs, e.g.
        behind NAT. Host names are resolved to IP addresses.
  ALTIBASE_PORT_NO (21121) / ALTIBASE_PORT_NO2 (21122)                         service ports
  ALTIBASE_REPLICATION_PORT_NO (31121) / ALTIBASE_REPLICATION_PORT_NO2 (31122) replication ports
"""
import os
import sys
import time
import socket

# Run directly (import vectordb_bench) without installing -- same idiom as
# tests/conftest.py.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pyodbc

from vectordb_bench.backend.clients.altibase.altibase import Altibase
from vectordb_bench.backend.clients.altibase.config import (
    AltibaseConfig,
    AltibaseHNSWConfig,
)
from vectordb_bench.backend.clients.api import MetricType

TABLE = "VDB_LAZY_T"
REPL = "REPVECLAZY"
PEER = "127.0.0.4"                        # free loopback host, used when both instances are on this machine

ROWS = int(os.environ.get("LR_ROWS", "1000"))
CYCLES = int(os.environ.get("LR_CYCLES", "10"))
DIM = int(os.environ.get("LR_DIM", "128"))
POLL = float(os.environ.get("LR_POLL", "0.001"))
REPL_TIMEOUT = 120                        # s to wait for a cycle to replicate

INST = {
    "s1": {"host": os.environ.get("ALTIBASE_MASTER_HOST", "").strip() or "127.0.0.1",    # master
           "port": os.environ.get("ALTIBASE_PORT_NO", "21121"),
           "repl_port": os.environ.get("ALTIBASE_REPLICATION_PORT_NO", "31121")},
    "s2": {"host": os.environ.get("ALTIBASE_STANDBY_HOST", "").strip() or "127.0.0.1",   # slave
           "port": os.environ.get("ALTIBASE_PORT_NO2", "21122"),
           "repl_port": os.environ.get("ALTIBASE_REPLICATION_PORT_NO2", "31122")},
}
def _is_loopback(host):
    return host == "localhost" or host.startswith("127.")


def _resolve(host):
    """Replication DDL takes an IP address, not a host name."""
    try:
        return socket.gethostbyname(host)
    except OSError:
        return host


def _repl_host(inst, var):
    """Address the other node uses to reach `inst` for replication."""
    explicit = os.environ.get(var, "").strip()
    if explicit:
        return _resolve(explicit)
    if SAME_MACHINE:
        return PEER
    return _resolve(INST[inst]["host"])


def check_nodes():
    """Two nodes on different machines must be reachable from each other, so a
    loopback address for only one of them cannot work."""
    if SAME_MACHINE:
        return True
    bad = [(inst, var) for inst, var in (("s1", "ALTIBASE_MASTER_REPL_HOST"), ("s2", "ALTIBASE_STANDBY_REPL_HOST"))
           if _is_loopback(INST[inst]["repl_host"])]
    for inst, var in bad:
        print(f"ERROR: the other node cannot reach {inst} at {INST[inst]['repl_host']}. Set {var} "
              f"(or the node's host) to an address reachable from the other node.", file=sys.stderr)
    return not bad


# Both instances on this machine (the original layout) or one node per machine.
SAME_MACHINE = _is_loopback(INST["s1"]["host"]) and _is_loopback(INST["s2"]["host"])
INST["s1"]["repl_host"] = _repl_host("s1", "ALTIBASE_MASTER_REPL_HOST")
INST["s2"]["repl_host"] = _repl_host("s2", "ALTIBASE_STANDBY_REPL_HOST")


def _conn_str(inst):
    c = INST[inst]
    return AltibaseConfig(
        host=c["host"], port=int(c["port"]), db_name="mydb", table_name=TABLE,
    ).to_dict()["connection_string"]


def raw_exec(inst, statements, ignore_errors=False):
    conn = pyodbc.connect(_conn_str(inst), autocommit=True, timeout=30)
    try:
        cur = conn.cursor()
        for sql in statements:
            try:
                cur.execute(sql)
            except pyodbc.Error:
                if not ignore_errors:
                    raise
    finally:
        conn.close()


def raw_query(inst, sql):
    conn = pyodbc.connect(_conn_str(inst), autocommit=True, timeout=30)
    try:
        cur = conn.cursor()
        cur.execute(sql)
        return cur.fetchall()
    finally:
        conn.close()


def sender_active(inst):
    for _ in range(4):
        try:
            rows = raw_query(inst, "SELECT STATUS FROM V$REPSENDER "
                                   f"WHERE REP_NAME = '{REPL}'")
        except pyodbc.Error:
            time.sleep(1)
            continue
        if rows and any(r[0] is not None for r in rows):
            return True
        if not rows:
            return False
        time.sleep(1)
    return False


def setup_lazy():
    """One-way LAZY (async, default) replication master s1 -> slave s2, on a fresh
    table. Both peers define the replication (slave first); only the master starts
    its sender. Returns True once the master sender is active."""
    for inst in ("s1", "s2"):
        raw_exec(inst, [
            f"ALTER REPLICATION {REPL} STOP",
            f"DROP REPLICATION {REPL}",
            f"DROP TABLE {TABLE}",
        ], ignore_errors=True)
        raw_exec(inst, [f"CREATE TABLE {TABLE} (id BIGINT PRIMARY KEY, v VECTOR({DIM}))"])
    # Default mode = lazy (no EAGER). Define on both, start only on the master.
    raw_exec("s2", [
        f"CREATE REPLICATION {REPL} WITH '{INST['s1']['repl_host']}', {INST['s1']['repl_port']} "
        f"FROM SYS.{TABLE} TO SYS.{TABLE}",
    ])
    raw_exec("s1", [
        f"CREATE REPLICATION {REPL} WITH '{INST['s2']['repl_host']}', {INST['s2']['repl_port']} "
        f"FROM SYS.{TABLE} TO SYS.{TABLE}",
    ])
    raw_exec("s1", [f"ALTER REPLICATION {REPL} START"])
    for _ in range(30):
        time.sleep(2)
        if sender_active("s1"):
            return True
    return False


def build_master_client():
    cfg = AltibaseConfig(
        host=INST["s1"]["host"], port=int(INST["s1"]["port"]), db_name="mydb",
        table_name=TABLE,
    )
    case = AltibaseHNSWConfig(metric_type=MetricType.L2)
    return Altibase(dim=DIM, db_config=cfg.to_dict(), db_case_config=case,
                    collection_name=TABLE, drop_old=False)


def teardown_lazy():
    """Stop and drop the lazy replication on both instances so REPVECLAZY does
    not dangle after the run and interfere with unrelated tests / benchmarks.
    Best effort: an unreachable instance and already-stopped / absent objects are
    ignored. The table is left in place."""
    for inst in ("s1", "s2"):
        try:
            raw_exec(inst, [f"ALTER REPLICATION {REPL} STOP",
                            f"DROP REPLICATION {REPL}"], ignore_errors=True)
        except pyodbc.Error:
            pass


def _run():
    print(f"async (lazy) replication timing: {CYCLES} cycles x {ROWS} rows/cycle, "
          f"dim {DIM}, single-thread insert, poll every {POLL}s\n")

    print("[setup] one-way lazy replication master(s1) -> slave(s2)")
    if not setup_lazy():
        print("FAIL: lazy replication sender did not become active")
        return 1

    client = build_master_client()
    rng = np.random.default_rng(12345)
    results = []   # (cycle, insert_s, replicate_s, total_s)

    # Dedicated slave connection for the count poll (avoid per-poll connect cost).
    s2 = pyodbc.connect(_conn_str("s2"), autocommit=True, timeout=30)
    s2_cur = s2.cursor()

    def slave_count():
        s2_cur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        return s2_cur.fetchone()[0]

    try:
        with client.init():
            for cyc in range(1, CYCLES + 1):
                base = (cyc - 1) * ROWS
                ids = list(range(base, base + ROWS))
                vecs = rng.random((ROWS, DIM), dtype=np.float32).tolist()
                target = cyc * ROWS

                t0 = time.time()
                _, exc = client.insert_embeddings(vecs, ids)   # one commit
                if exc is not None:
                    print(f"  cycle {cyc:02d}: insert FAILED: {exc}")
                    return 1
                t_ins = time.time()

                # Poll the slave until this cycle's rows have all replicated.
                deadline = t_ins + REPL_TIMEOUT
                while True:
                    c = slave_count()
                    if c >= target:
                        break
                    if time.time() > deadline:
                        print(f"  cycle {cyc:02d}: TIMEOUT after {REPL_TIMEOUT}s "
                              f"(slave {c}/{target})")
                        return 1
                    time.sleep(POLL)
                t_rep = time.time()

                insert_s, replicate_s, total_s = t_ins - t0, t_rep - t_ins, t_rep - t0
                results.append((cyc, insert_s, replicate_s, total_s))
                print(f"  cycle {cyc:02d}: insert {insert_s:6.3f}s | "
                      f"replicate {replicate_s:6.3f}s | total {total_s:6.3f}s")
    finally:
        s2.close()

    n = len(results)
    avg_ins = sum(r[1] for r in results) / n
    avg_rep = sum(r[2] for r in results) / n
    avg_tot = sum(r[3] for r in results) / n

    print("\n===================== report =====================")
    print(f"  {'cycle':>5} {'insert(s)':>10} {'replicate(s)':>13} {'total(s)':>10}")
    for cyc, ins, rep, tot in results:
        print(f"  {cyc:>5} {ins:>10.3f} {rep:>13.3f} {tot:>10.3f}")
    print(f"  {'-'*5} {'-'*10} {'-'*13} {'-'*10}")
    print(f"  {'avg':>5} {avg_ins:>10.3f} {avg_rep:>13.3f} {avg_tot:>10.3f}")
    print(f"\n{n} cycles x {ROWS} rows; total average time per cycle: "
          f"{avg_tot:.3f}s (insert {avg_ins:.3f}s + async replicate {avg_rep:.3f}s)")
    return 0


def main():
    """Run the timing cycles, then always drop REPVECLAZY (see teardown_lazy) so
    it does not dangle into an unrelated test or benchmark."""
    if not check_nodes():
        return 2
    print(f"master s1: {INST['s1']['host']}:{INST['s1']['port']}  (replication address "
          f"{INST['s1']['repl_host']}:{INST['s1']['repl_port']})")
    print(f"slave  s2: {INST['s2']['host']}:{INST['s2']['port']}  (replication address "
          f"{INST['s2']['repl_host']}:{INST['s2']['repl_port']})")
    try:
        return _run()
    finally:
        teardown_lazy()


if __name__ == "__main__":
    sys.exit(main())
