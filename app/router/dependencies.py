"""
Shared FastAPI dependency functions used across route modules.
"""

from fastapi import Depends

from app.service.key.key_manager import KeyManager, get_key_manager_instance


async def get_key_manager() -> KeyManager:
    """Retrieve the singleton KeyManager instance."""
    return await get_key_manager_instance()


async def get_next_working_key(
    key_manager: KeyManager = Depends(get_key_manager),
) -> str:
    """Get the next available API key via the KeyManager."""
    return await key_manager.get_next_working_key()
