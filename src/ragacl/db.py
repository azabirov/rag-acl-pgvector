from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine


class UnsafeDatabaseRole(RuntimeError):
    """Политики доступа не действуют на роль, под которой подключился API."""


@asynccontextmanager
async def user_connection(engine: AsyncEngine, user_id: UUID) -> AsyncIterator[AsyncConnection]:
    """Транзакция, в которой видны только документы указанного пользователя.

    Третий аргумент set_config (is_local = true) сбрасывает значение в конце
    транзакции, поэтому соединение возвращается в пул без чужих прав.
    """
    async with engine.begin() as connection:
        await connection.execute(
            text("SELECT set_config('app.user_id', :user_id, true)"), {"user_id": str(user_id)}
        )
        yield connection


async def assert_rls_enforced(engine: AsyncEngine) -> None:
    """Не даёт API стартовать, если RLS для него отключён.

    Самая частая ошибка: приложение подключено суперпользователем. Всё работает,
    тесты на поиск проходят, а политики молча игнорируются.
    """
    async with engine.connect() as connection:
        privileged = await connection.scalar(
            text("SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user")
        )
        protected = await connection.scalar(
            text(
                """
                SELECT count(*) FROM pg_class
                WHERE oid IN ('documents'::regclass, 'chunks'::regclass)
                  AND relrowsecurity AND relforcerowsecurity
                """
            )
        )
    if privileged:
        raise UnsafeDatabaseRole("Роль API обходит RLS: нужна роль без SUPERUSER и BYPASSRLS")
    if protected != 2:
        raise UnsafeDatabaseRole("На таблицах documents и chunks не включён FORCE RLS")
