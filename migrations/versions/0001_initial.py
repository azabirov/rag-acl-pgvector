"""Документы, фрагменты, группы и политики доступа"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

UPGRADE = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    # --- Пользователи и группы -------------------------------------------------
    """
    CREATE TABLE users (
        id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        login      text NOT NULL UNIQUE,
        is_active  boolean NOT NULL DEFAULT true
    )
    """,
    """
    CREATE TABLE groups (
        id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        slug  text NOT NULL UNIQUE
    )
    """,
    """
    CREATE TABLE user_groups (
        user_id   uuid NOT NULL REFERENCES users ON DELETE CASCADE,
        group_id  uuid NOT NULL REFERENCES groups ON DELETE CASCADE,
        PRIMARY KEY (user_id, group_id)
    )
    """,
    # --- Документы -------------------------------------------------------------
    """
    CREATE TABLE documents (
        id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        source_key    text NOT NULL UNIQUE,
        title         text NOT NULL,
        content_hash  text NOT NULL,
        updated_at    timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE document_groups (
        document_id  uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
        group_id     uuid NOT NULL REFERENCES groups ON DELETE RESTRICT,
        PRIMARY KEY (group_id, document_id)
    )
    """,
    "CREATE INDEX document_groups_document_id_idx ON document_groups (document_id)",
    """
    CREATE TABLE chunks (
        id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        document_id      uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
        ordinal          integer NOT NULL,
        clause           text,
        heading          text NOT NULL,
        content          text NOT NULL,
        content_hash     text NOT NULL,
        embedding_model  text NOT NULL,
        embedding        vector(1024) NOT NULL,
        tsv              tsvector NOT NULL GENERATED ALWAYS AS (
            setweight(to_tsvector('russian', heading), 'B') ||
            setweight(to_tsvector('russian', content), 'A')
        ) STORED
    )
    """,
    "CREATE INDEX chunks_document_id_idx ON chunks (document_id)",
    # GIN-индекса по tsv нет намеренно: под RLS он не используется, см. docs/decisions.md
    "CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)",
    # --- Права доступа ---------------------------------------------------------
    # Функция работает от имени владельца, поэтому роли API не нужен доступ
    # к таблицам групп: она узнаёт только список своих документов.
    # Если app.user_id не задан, пользователь равен NULL и список пуст.
    """
    CREATE FUNCTION visible_document_ids() RETURNS SETOF uuid
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp
    AS $$
        SELECT DISTINCT dg.document_id
        FROM public.users u
        JOIN public.user_groups ug ON ug.user_id = u.id
        JOIN public.document_groups dg ON dg.group_id = ug.group_id
        WHERE u.is_active
          AND u.id = nullif(current_setting('app.user_id', true), '')::uuid
    $$
    """,
    "REVOKE ALL ON FUNCTION visible_document_ids() FROM PUBLIC",
    "GRANT EXECUTE ON FUNCTION visible_document_ids() TO ragacl_app",
    # FORCE нужен, чтобы политики действовали и на владельца таблиц.
    "ALTER TABLE documents ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE documents FORCE ROW LEVEL SECURITY",
    "ALTER TABLE chunks ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE chunks FORCE ROW LEVEL SECURITY",
    # Именно IN (SELECT ...): с ANY (ARRAY(...)) планировщик считает, что доступно
    # около 10 документов, и никогда не выбирает HNSW. См. docs/decisions.md.
    """
    CREATE POLICY documents_read ON documents FOR SELECT TO ragacl_app
    USING (id IN (SELECT visible_document_ids()))
    """,
    """
    CREATE POLICY chunks_read ON chunks FOR SELECT TO ragacl_app
    USING (document_id IN (SELECT visible_document_ids()))
    """,
    "CREATE POLICY documents_ingest ON documents TO ragacl_ingest USING (true) WITH CHECK (true)",
    "CREATE POLICY chunks_ingest ON chunks TO ragacl_ingest USING (true) WITH CHECK (true)",
    "GRANT SELECT ON documents, chunks TO ragacl_app",
    """
    GRANT SELECT, INSERT, UPDATE, DELETE
    ON users, groups, user_groups, documents, document_groups, chunks TO ragacl_ingest
    """,
    # --- Полнотекстовый запрос -------------------------------------------------
    # plainto_tsquery соединяет слова через И, и вопрос целиком почти никогда
    # не совпадает с пунктом документа. Здесь слова соединяются через ИЛИ,
    # а порядок определяет ts_rank.
    r"""
    CREATE FUNCTION any_word_tsquery(question text) RETURNS tsquery
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        SELECT coalesce(
            string_agg(
                '''' || replace(replace(lexeme, '\', '\\'), '''', '''''') || '''', ' | '
            ), ''
        )::tsquery
        FROM unnest(to_tsvector('pg_catalog.russian', question))
    $$
    """,
]

DOWNGRADE = [
    "DROP TABLE chunks, document_groups, documents, user_groups, groups, users CASCADE",
    "DROP FUNCTION any_word_tsquery(text)",
    "DROP FUNCTION visible_document_ids()",
]


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE:
        op.execute(statement)
