-- Роли создаются отдельно от миграций: они общие на весь кластер PostgreSQL.
-- Пароли ниже только для локального запуска. В другом окружении смените их:
--   ALTER ROLE ragacl_app PASSWORD '...';
DO $$
BEGIN
    -- Роль API: читает документы и дописывает журнал, политики RLS на неё действуют всегда.
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ragacl_app') THEN
        CREATE ROLE ragacl_app LOGIN PASSWORD 'ragacl_app' NOSUPERUSER NOBYPASSRLS;
    END IF;
    -- Роль загрузчика: пишет документы, к API отношения не имеет.
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ragacl_ingest') THEN
        CREATE ROLE ragacl_ingest LOGIN PASSWORD 'ragacl_ingest' NOSUPERUSER NOBYPASSRLS;
    END IF;
END
$$;
