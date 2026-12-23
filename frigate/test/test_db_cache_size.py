"""Every process keeps its SQLite caches small.

Each thread that queries the database has its own connection, and keeps the
connection and its cache afterwards. The API runs handlers on up to 40 threads,
so a large cache could add up to many gigabytes.
"""

import os
import tempfile
import threading
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from frigate.app import FrigateApp
from frigate.const import DB_CACHE_SIZE
from frigate.db.sqlitevecq import SqliteVecQueueDatabase
from frigate.embeddings.maintainer import EmbeddingMaintainer
from frigate.record.record import RecordProcess

# default size of the threadpool that FastAPI runs sync handlers on
API_THREADS = 40
MAX_TOTAL_CACHE_MB = 2048


class DatabaseOpened(Exception):
    """Raised in place of opening the database, to stop the caller there."""


class TestDatabaseCacheSize(unittest.TestCase):
    def _cache_size(self, database: str, open_database: Callable[[], None]) -> int:
        """Return the cache_size pragma a process opens its database with."""
        with (
            patch(database, side_effect=DatabaseOpened) as db_cls,
            self.assertRaises(DatabaseOpened),
        ):
            open_database()

        return db_cls.call_args.kwargs["pragmas"]["cache_size"]

    def test_every_process_limits_its_cache(self) -> None:
        config = SimpleNamespace(
            database=SimpleNamespace(path="unused.db"), cameras={}, logger=None
        )

        def open_main() -> None:
            app = FrigateApp.__new__(FrigateApp)
            app.config_holder = SimpleNamespace(config=config)
            app.bind_database()

        def open_recording() -> None:
            process = RecordProcess(config, MagicMock())
            process.pre_run_setup = MagicMock()
            process.run()

        def open_embeddings() -> None:
            with (
                patch("frigate.embeddings.maintainer.CameraConfigUpdateSubscriber"),
                patch("frigate.embeddings.maintainer.ConfigSubscriber"),
            ):
                EmbeddingMaintainer(config, MagicMock(), MagicMock())

        for database, open_database in (
            ("frigate.app.SqliteVecQueueDatabase", open_main),
            ("frigate.record.record.SqliteQueueDatabase", open_recording),
            ("frigate.embeddings.maintainer.SqliteVecQueueDatabase", open_embeddings),
        ):
            with self.subTest(database):
                cache_size = self._cache_size(database, open_database)

                # a positive size is a number of pages rather than KiB
                self.assertLess(cache_size, 0)
                self.assertLessEqual(
                    -cache_size * API_THREADS / 1024, MAX_TOTAL_CACHE_MB
                )

    def test_each_thread_gets_a_cache_of_that_size(self) -> None:
        """Why the size is multiplied: threads don't share a connection."""
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        db = SqliteVecQueueDatabase(
            os.path.join(tmp_dir.name, "test.db"),
            pragmas={"cache_size": DB_CACHE_SIZE},
        )
        self.addCleanup(db.stop)
        threads = 3
        # hold every thread until all have queried, so none is reused
        barrier = threading.Barrier(threads, timeout=10)

        def query(_: int) -> tuple[int, int]:
            (size,) = db.execute_sql(
                "SELECT cache_size FROM pragma_cache_size"
            ).fetchone()
            barrier.wait()
            connection = id(db.connection())
            barrier.wait()
            db.close()
            return size, connection

        with ThreadPoolExecutor(threads) as executor:
            results = list(executor.map(query, range(threads)))

        self.assertEqual([size for size, _ in results], [DB_CACHE_SIZE] * threads)
        self.assertEqual(len({connection for _, connection in results}), threads)


if __name__ == "__main__":
    unittest.main()
