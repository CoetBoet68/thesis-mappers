"""Settings, DB pool and private routes without model downloads or network access."""

import os
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException

TEST_ENV = {
    "DB_HOST": "postgres.postgres.svc.cluster.local",
    "DB_NAME": "test_database",
    "DB_USER": "test_user",
    "DB_PASSWORD": "for-test-only@/?#%:x",
    "API_KEY": "test-api-only",
}


class SettingsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, TEST_ENV, clear=True))
        self.enterContext(patch("dotenv.load_dotenv", return_value=False))
        from app.core.config import Settings

        self.settings = Settings.from_env

    def test_missing_and_blank_settings_stop_startup(self):
        for name in TEST_ENV:
            for blank in (None, "", "   "):
                with self.subTest(name=name), patch.dict(os.environ):
                    if blank is None:
                        del os.environ[name]
                    else:
                        os.environ[name] = blank
                    with self.assertRaisesRegex(RuntimeError, f"Missing required setting: {name}$"):
                        self.settings()

    async def test_invalid_key_denied_and_health_remains_public(self):
        from app.core import security
        # The routes package also imports inference handlers. Keep the model offline.
        with patch.dict(sys.modules, {"app.services.model_loader": Mock()}):
            from app.routes.health import health

        with patch.object(security, "settings", self.settings()):
            for value in (None, "", "wrong"):
                with self.assertRaises(HTTPException) as response:
                    await security.verify_api_key(value)
                self.assertEqual(response.exception.status_code, 401)
            await security.verify_api_key(TEST_ENV["API_KEY"])
            self.assertEqual(await health(), {"status": "ok"})

    async def test_pool_inherits_tls_and_uses_supplied_credentials(self):
        from app.core import db

        with (
            patch.dict(os.environ, PGSSLMODE="verify-full", PGSSLROOTCERT="/run/postgres-tls/ca.crt"),
            patch.object(db, "settings", self.settings()),
            patch.object(db, "_DB_POOL", None),
            patch.object(db.asyncpg, "create_pool", new_callable=AsyncMock) as create,
        ):
            pool = await db.init_db_pool()
            self.assertIs(await db.get_db_pool(), pool)
            create.assert_awaited_once()
            params = create.await_args.kwargs
            self.assertEqual(params["host"], TEST_ENV["DB_HOST"])
            self.assertEqual(params["password"], TEST_ENV["DB_PASSWORD"])
            self.assertNotIn("ssl", params)
            self.assertNotIn("dsn", params)
            self.assertNotIn(TEST_ENV["DB_PASSWORD"], repr(db.settings))
            self.assertNotIn(TEST_ENV["API_KEY"], repr(db.settings))
            await db.close_db_pool()
            pool.close.assert_awaited_once()
