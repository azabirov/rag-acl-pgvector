"""Журнал доступа: кто что спросил и какие документы получил"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

UPGRADE = [
    # Пользователя подставляет база из той же настройки, по которой работает RLS:
    # API не может записать обращение на чужое имя или забыть его указать.
    # Источники хранятся текстом, а не ссылками: запись должна пережить удаление документа.
    """
    CREATE TABLE access_log (
        id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        created_at  timestamptz NOT NULL DEFAULT now(),
        user_id     uuid NOT NULL DEFAULT nullif(current_setting('app.user_id', true), '')::uuid,
        action      text NOT NULL CHECK (action IN ('search', 'ask')),
        question    text NOT NULL,
        sources     text[] NOT NULL
    )
    """,
    # Только добавление и только этих колонок. Читать, менять и удалять записи API не может,
    # а загрузчику документов журнал не нужен совсем.
    "GRANT INSERT (action, question, sources) ON access_log TO ragacl_app",
]


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TABLE access_log")
