-- Silence Forensics + Dead-Zone Radio Twin persistence. Safe to run more than once.
-- (silence_events itself is created by LocationShare's 20261218_offline_fall_silence_groundwork.sql in the main repo.)

create unique index if not exists silence_events_card_start_uidx on public.silence_events (travel_card_id, started_at);

-- One advisory when several trips go dark together in one area, instead of several competing emergencies.
create table if not exists public.corridor_outages (
  id               uuid primary key default gen_random_uuid(),
  area             text not null,                 -- coarse grid cell id
  card_ids         uuid[] not null,
  first_dark       timestamptz not null,
  last_dark        timestamptz not null,
  share            numeric,
  detected_bucket  bigint not null,               -- floor(epoch / 30 min): dedupes repeated detections
  recovered_at     timestamptz,
  created_at       timestamptz not null default now()
);
create unique index if not exists corridor_outages_area_bucket_uidx on public.corridor_outages (area, detected_bucket);
alter table public.corridor_outages enable row level security;   -- service role writes; add an admin SELECT policy for the dashboard layer

-- Speeds up the crowd-sourced coverage map query (recent fixes, all travellers).
create index if not exists locations_recorded_at_idx on public.locations (recorded_at desc);
