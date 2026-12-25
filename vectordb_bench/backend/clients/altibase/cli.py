from typing import Annotated, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .config import DEFAULT_ALTIBASE_ODBC_DRIVER


class AltibaseTypedDict(CommonTypedDict):
    user_name: Annotated[
        str,
        click.option("--username", type=str, help="Db username", default="SYS", show_default=True),
    ]
    password: Annotated[
        str,
        click.option("--password", type=str, help="Db password", default="MANAGER", show_default=True),
    ]
    host: Annotated[
        str,
        click.option("--host", type=str, help="Db host", default="127.0.0.1", show_default=True),
    ]
    port: Annotated[
        int,
        click.option("--port", type=int, help="Db port", default=21121, show_default=True),
    ]
    db_name: Annotated[
        str,
        click.option("--db-name", type=str, help="Database name", default="mydb", show_default=True),
    ]
    odbc_driver: Annotated[
        str,
        click.option(
            "--odbc-driver",
            type=str,
            help="Path to the Altibase ODBC driver .so",
            default=DEFAULT_ALTIBASE_ODBC_DRIVER,
            show_default=True,
        ),
    ]
    tablespace: Annotated[
        str,
        click.option(
            "--tablespace",
            type=str,
            help="Data-table tablespace; empty=memory HNSW, e.g. SYS_TBS_DISK_DATA for on-disk HNSW",
            default="",
            show_default=True,
        ),
    ]


class AltibaseHNSWTypedDict(AltibaseTypedDict):
    m: Annotated[
        int | None,
        click.option("--m", type=int, help="HNSW M (max connections per layer)", required=False),
    ]
    ef_construction: Annotated[
        int | None,
        click.option("--ef-construction", type=int, help="HNSW EFCONSTRUCTION", required=False),
    ]
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, help="HNSW ef search (HNSW_EF_SEARCH hint)", required=False),
    ]
    parallel: Annotated[
        int | None,
        click.option("--parallel", type=int, help="Parallel degree for index build", required=False),
    ]
    create_index_before_load: Annotated[
        bool | None,
        click.option(
            "--create-index-before-load/--skip-create-index-before-load",
            type=bool,
            default=None,
            help="Create the HNSW index on the empty table, before any row is inserted. "
            "Default: on for StreamingPerformanceCase (it searches while inserting), off otherwise",
        ),
    ]
    create_index_after_load: Annotated[
        bool | None,
        click.option(
            "--create-index-after-load/--skip-create-index-after-load",
            type=bool,
            default=None,
            help="Build the HNSW index after the load (optimize). "
            "Default: the opposite of --create-index-before-load",
        ),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(AltibaseHNSWTypedDict)
def AltibaseHNSW(**parameters: Unpack[AltibaseHNSWTypedDict]):
    from .config import AltibaseConfig, AltibaseHNSWConfig

    # A streaming case searches while rows are still being inserted and calls
    # optimize() only after the last row, so the index has to exist up front.
    # With --streaming-preload-rows the runner calls optimize() right after the
    # preload, before the first streamed row: the index is then bulk-built there.
    before_load = parameters["create_index_before_load"]
    if before_load is None:
        before_load = parameters["case_type"] == "StreamingPerformanceCase" and not parameters.get(
            "streaming_preload_rows"
        )
    after_load = parameters["create_index_after_load"]
    if after_load is None:
        after_load = not before_load

    run(
        db=DB.Altibase,
        db_config=AltibaseConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["username"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            db_name=parameters["db_name"],
            odbc_driver=parameters["odbc_driver"],
            tablespace=parameters["tablespace"],
        ),
        db_case_config=AltibaseHNSWConfig(
            M=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            parallel=parameters["parallel"],
            create_index_before_load=before_load,
            create_index_after_load=after_load,
        ),
        **parameters,
    )
