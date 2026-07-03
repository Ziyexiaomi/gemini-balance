import os

# Set required environment variables before any app module imports.
# Settings is instantiated at module load time, so these must be present
# before the first import of app.config.config.
os.environ.setdefault("MYSQL_HOST", "localhost")
os.environ.setdefault("MYSQL_PORT", "3306")
os.environ.setdefault("MYSQL_USER", "test_user")
os.environ.setdefault("MYSQL_PASSWORD", "test_password")
os.environ.setdefault("MYSQL_DATABASE", "test_db")
os.environ.setdefault("API_KEYS", '["test-key-1", "test-key-2"]')
os.environ.setdefault("ALLOWED_TOKENS", '["test-token-1", "test-token-2"]')
os.environ.setdefault("LOG_LEVEL", "WARNING")

import pytest
