-- =============================================================
-- Supabase Setup for ArcFace 512-dim — Run in SQL Editor
-- =============================================================

-- 1. Enable pgvector
create extension if not exists vector;

-- 2. Drop old table if upgrading from 192-dim
drop table if exists profiles;

-- 3. Create profiles table with 512-dim vector
create table profiles (
  id             bigint generated always as identity primary key,
  name           text not null,
  face_embedding vector(512) not null,
  created_at     timestamptz default now()
);

-- 4. Index for fast cosine similarity search
create index on profiles using ivfflat (face_embedding vector_cosine_ops) with (lists = 100);

-- 5. RPC function: match face using cosine similarity
create or replace function match_face(query_embedding vector(512), match_threshold float default 0.5)
returns table (id bigint, name text, similarity float)
language sql stable
as $$
  select
    p.id,
    p.name,
    1 - (p.face_embedding <=> query_embedding) as similarity
  from profiles p
  where 1 - (p.face_embedding <=> query_embedding) > match_threshold
  order by p.face_embedding <=> query_embedding
  limit 1;
$$;
