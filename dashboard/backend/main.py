"""Read-only analytics API for the Game Show Entity-Centric ABSA dashboard."""
import os
import logging
from elasticsearch import Elasticsearch
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')

app = FastAPI(title='Game Show ABSA Dashboard API', version='2.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_methods=['GET', 'POST'], allow_headers=['*'])

@contextmanager
def db_cursor():
    try:
        conn = psycopg2.connect(
            host=os.getenv('POSTGRES_HOST', '127.0.0.1'),
            port=int(os.getenv('POSTGRES_PORT', '5435')),
            dbname=os.getenv('POSTGRES_DB', 'absa_gameshow'),
            user=os.getenv('POSTGRES_USER', 'absa'),
            password=os.getenv('POSTGRES_PASSWORD', 'absa_password'),
            connect_timeout=5,
        )
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail='Cannot connect to PostgreSQL') from exc
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur
    finally:
        conn.close()

def query_all(sql, params=None):
    try:
        with db_cursor() as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail='Database query failed') from exc

import json
import shutil
from functools import lru_cache

GROUPS = {'artists': 'ARTIST', 'teams': 'TEAM', 'performances': 'PERFORMANCE', 'shows': 'SHOW'}
DICTIONARY = ROOT / 'annotation' / 'entity_dictionary.json'

def normalize_key(value):
    return ' '.join(value.strip().lower().split())

@lru_cache(maxsize=4)
def load_dictionary(version):
    data = json.loads(DICTIONARY.read_text(encoding='utf-8-sig'))
    candidates = {}
    catalog = []
    for group, kind in GROUPS.items():
        for item in data[group]:
            name = item['canonical_name']
            catalog.append({'value': name, 'label': name, 'entity_type': kind})
            for alias in [name, *item.get('aliases', [])]:
                key = (kind, normalize_key(alias))
                if key[1]:
                    candidates.setdefault(key, set()).add(name)
    mapping = [{'kind': kind, 'alias': alias, 'canonical': next(iter(names))}
               for (kind, alias), names in candidates.items() if len(names) == 1]
    return mapping, catalog

def dictionary_data():
    return load_dictionary(DICTIONARY.stat().st_mtime_ns)

def analytics_query(sql, params=None):
    mapping, _ = dictionary_data()
    prefix = """WITH dictionary_map AS (
        SELECT * FROM jsonb_to_recordset(%s::jsonb)
        AS m(kind text, alias text, canonical text)
    ), normalized_aspects AS (
        SELECT a.comment_id, a.video_id, a.published_at, a.aspect, a.sentiment,
               COALESCE(m.canonical, a.entity) AS entity,
               a.entity_type,
               CASE WHEN m.canonical IS NULL THEN 'UNKNOWN' ELSE a.entity_type END AS entity_group
        FROM absa_aspects a LEFT JOIN dictionary_map m
          ON m.kind = a.entity_type
         AND m.alias = lower(btrim(regexp_replace(a.entity, '[[:space:]]+', ' ', 'g')))
    ) """
    sql = sql.replace('absa_aspects', 'normalized_aspects')
    if sql.lstrip().upper().startswith('WITH '):
        sql = ', ' + sql.lstrip()[5:]
    return query_all(prefix + sql, [json.dumps(mapping, ensure_ascii=False)] + list(params or []))

# Elasticsearch resolves full-text matches; PostgreSQL retains canonical filters.
ES_INDEX = os.getenv('ELASTICSEARCH_INDEX', 'absa-enriched-comments')
es = Elasticsearch(os.getenv('ELASTICSEARCH_URL', 'http://127.0.0.1:9200'), request_timeout=15)
search_logger = logging.getLogger('uvicorn.error')

@lru_cache(maxsize=128)
def search_comment_ids(search, cache_bucket):
    # Short-lived shared cache for the parallel dashboard analytics requests.
    query = {'bool': {'should': [
        {'multi_match': {'query': search, 'fields': ['raw_text', 'cleaned_text', 'author'], 'operator': 'and'}},
        {'term': {'video_id': search}},
        {'term': {'comment_id': search}}
    ], 'minimum_should_match': 1}}
    ids = []
    scroll_id = None
    try:
        response = es.search(index=ES_INDEX, query=query, source=False,
                             size=1000, scroll='30s', sort=['_doc'])
        while True:
            scroll_id = response.get('_scroll_id', scroll_id)
            hits = response['hits']['hits']
            if not hits:
                break
            ids.extend(hit['_id'] for hit in hits)
            if len(ids) > 50000:
                raise HTTPException(422, 'Qua nhieu ket qua tim kiem; hay nhap tu khoa cu the hon')
            response = es.scroll(scroll_id=scroll_id, scroll='30s')
        search_logger.info('ES_SEARCH matches=%s index=%s', len(ids), ES_INDEX)
        return tuple(ids)
    except HTTPException:
        raise
    except Exception as exc:
        search_logger.exception('Elasticsearch search failed')
        raise HTTPException(503, 'Elasticsearch search unavailable') from exc
    finally:
        if scroll_id:
            try:
                es.clear_scroll(scroll_id=scroll_id)
            except Exception:
                search_logger.warning('Cannot clear Elasticsearch scroll')

@app.get('/api/dashboard/search-health')
def search_health():
    try:
        return {'status': 'ok', 'backend': 'elasticsearch', 'index': ES_INDEX,
                'documents': es.count(index=ES_INDEX)['count']}
    except Exception as exc:
        raise HTTPException(503, 'Elasticsearch index unavailable') from exc

# Filters are defined on comments, with EXISTS for triplet filters to avoid
# multiplying comment counts when one comment contains several ABSA triplets.
def where_comments(video_id=None, entity=None, aspect=None, sentiment=None, start_date=None, end_date=None, search=None, entity_group=None):
    clauses = ['TRUE']
    params = []
    if video_id:
        clauses.append('c.video_id = %s')
        params.append(video_id)
    if start_date:
        clauses.append('c.published_at >= %s')
        params.append(start_date)
    if end_date:
        clauses.append('c.published_at < (%s::date + INTERVAL \'1 day\')')
        params.append(end_date)
    if search and search.strip():
        import time
        ids = search_comment_ids(search.strip(), int(time.time() // 5))
        clauses.append('c.comment_id = ANY(%s::text[])')
        params.append(list(ids))
    if entity or aspect or sentiment or entity_group:
        parts = ['a.comment_id = c.comment_id']
        if entity_group:
            parts.append('a.entity_group = %s')
            params.append(entity_group)
        if entity:
            parts.append('a.entity = %s')
            params.append(entity)
        if aspect:
            parts.append('a.aspect = %s')
            params.append(aspect)
        if sentiment:
            parts.append('a.sentiment = %s')
            params.append(sentiment)
        clauses.append('EXISTS (SELECT 1 FROM absa_aspects a WHERE ' + ' AND '.join(parts) + ')')
    return ' AND '.join(clauses), params

# For ABSA charts, apply the selected triplet filters to the same triplet.
def where_triplets(entity=None, aspect=None, sentiment=None, entity_group=None):
    clauses = ['TRUE']
    params = []
    for column, value in [('entity', entity), ('aspect', aspect), ('sentiment', sentiment), ('entity_group', entity_group)]:
        if value:
            clauses.append(f'a.{column} = %s')
            params.append(value)
    return ' AND '.join(clauses), params

from fastapi import Depends
from pydantic import BaseModel

class Filters(BaseModel):
    video_id: str | None = None
    entity: str | None = None
    entity_group: str | None = None
    aspect: str | None = None
    sentiment: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    search: str | None = None

def get_filters(
    video_id: str | None = None, entity: str | None = None,
    aspect: str | None = None, sentiment: str | None = None,
    entity_group: str | None = None,
    start_date: date | None = None, end_date: date | None = None,
    search: str | None = Query(default=None, max_length=200),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(status_code=422, detail='start_date must not exceed end_date')
    return Filters(video_id=video_id, entity=entity, entity_group=entity_group, aspect=aspect, sentiment=sentiment,
                   start_date=start_date, end_date=end_date, search=search)

def base_comments(f):
    return where_comments(**f.model_dump())

def base_triplets(f):
    # Restrict to the selected comment universe, plus filters on the ABSA rows.
    comment_where, cp = base_comments(f)
    triplet_where, ap = where_triplets(f.entity, f.aspect, f.sentiment, f.entity_group)
    return f'JOIN enriched_comments c ON c.comment_id = a.comment_id WHERE ({comment_where}) AND ({triplet_where})', cp + ap

@app.get('/health')
def health():
    return {'status': 'ok', 'database': query_all('SELECT 1 AS connected')[0]['connected'] == 1}

@app.get('/api/dashboard/options')
def options():
    _, catalog = dictionary_data()
    observed = analytics_query("""SELECT entity AS value, entity AS label, entity_group AS entity_type,
                                    COUNT(*) AS count FROM absa_aspects
                                    GROUP BY entity, entity_group""")
    counts = {(r['entity_type'], r['value']): r['count'] for r in observed}
    entities = [{**r, 'count': counts.get((r['entity_type'], r['value']), 0)} for r in catalog]
    entities.extend(r for r in observed if r['entity_type'] == 'UNKNOWN')
    return {
        'videos': query_all('SELECT video_id AS value, video_id AS label FROM enriched_comments GROUP BY video_id ORDER BY video_id'),
        'entities': sorted(entities, key=lambda r: (r['entity_type'], -r['count'], r['label'].lower())),
        'aspects': query_all('SELECT aspect AS value, aspect AS label FROM absa_aspects WHERE aspect IS NOT NULL GROUP BY aspect ORDER BY COUNT(*) DESC, aspect'),
    }

@app.get('/api/dashboard/overview')
def overview(f: Filters = Depends(get_filters)):
    where, params = base_comments(f)
    result = analytics_query(f'''SELECT COUNT(*) AS total_comments, COUNT(DISTINCT c.video_id) AS total_videos
                            FROM enriched_comments c WHERE {where}''', params)[0]
    join, p = base_triplets(f)
    absa = analytics_query(f'''SELECT COUNT(*) AS total_aspects, COUNT(DISTINCT (a.entity_group, a.entity)) AS total_entities
                         FROM absa_aspects a {join}''', p)[0]
    return {**result, **absa}

@app.get('/api/dashboard/sentiments')
def sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT a.sentiment AS sentiment, COUNT(*) AS count FROM absa_aspects a {join}
                         GROUP BY a.sentiment ORDER BY count DESC''', p)

@app.get('/api/dashboard/aspects')
def aspects(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT a.aspect AS aspect, COUNT(*) AS count FROM absa_aspects a {join}
                         GROUP BY a.aspect ORDER BY count DESC LIMIT 20''', p)

@app.get('/api/dashboard/entities')
def entities(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT a.entity AS entity, a.entity_group AS entity_type, COUNT(*) AS count FROM absa_aspects a {join}
                         AND a.entity IS NOT NULL GROUP BY a.entity, a.entity_group ORDER BY count DESC LIMIT 20''', p)

@app.get('/api/dashboard/trends')
def trends(f: Filters = Depends(get_filters)):
    where, p = base_comments(f)
    return analytics_query(f'''SELECT DATE(c.published_at) AS date, COUNT(*) AS count FROM enriched_comments c
                         WHERE {where} AND c.published_at IS NOT NULL
                         GROUP BY DATE(c.published_at) ORDER BY date''', p)

@app.get('/api/dashboard/sentiment-timeline')
def sentiment_timeline(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT DATE(a.published_at) AS date,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU"
                         FROM absa_aspects a {join} AND a.published_at IS NOT NULL
                         GROUP BY DATE(a.published_at) ORDER BY date''', p)

@app.get('/api/dashboard/entity-sentiments')
def entity_sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT a.entity AS name, a.entity_group AS entity_type,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU",
                         COUNT(*) AS total FROM absa_aspects a {join} AND a.entity IS NOT NULL
                         GROUP BY a.entity, a.entity_group ORDER BY total DESC LIMIT 12''', p)

@app.get('/api/dashboard/aspect-sentiments')
def aspect_sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return analytics_query(f'''SELECT a.aspect AS name,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU",
                         COUNT(*) AS total FROM absa_aspects a {join}
                         GROUP BY a.aspect ORDER BY total DESC LIMIT 12''', p)

@app.get('/api/dashboard/video-comparison')
def video_comparison(f: Filters = Depends(get_filters)):
    where, p = base_comments(f)
    # Aggregate comments and triplets independently to prevent double counting.
    triplet_where, tp = where_triplets(f.entity, f.aspect, f.sentiment, f.entity_group)
    return analytics_query(f'''WITH filtered AS (
                            SELECT c.comment_id, c.video_id FROM enriched_comments c WHERE {where}
                         ), counts AS (
                            SELECT video_id, COUNT(*) AS comments FROM filtered GROUP BY video_id
                         ), stats AS (
                            SELECT a.video_id,
                              COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                              COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                              COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU",
                              COUNT(*) AS total_aspects
                            FROM absa_aspects a JOIN filtered f ON f.comment_id = a.comment_id
                            WHERE {triplet_where} GROUP BY a.video_id
                         )
                         SELECT counts.video_id, counts.comments, COALESCE(stats."POS", 0) AS "POS",
                                COALESCE(stats."NEG", 0) AS "NEG", COALESCE(stats."NEU", 0) AS "NEU",
                                COALESCE(stats.total_aspects, 0) AS total_aspects
                         FROM counts LEFT JOIN stats USING(video_id) ORDER BY comments DESC''', p + tp)

@app.get('/api/dashboard/comments')
def comments(f: Filters = Depends(get_filters), limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    # Preserve the original array response for older clients.
    return comments_page(f, limit, offset)['items']

@app.get('/api/dashboard/comments/{comment_id}')
def comment_detail(comment_id: str):
    """Return the stored AI extraction and normalized ABSA triplets for one comment."""
    rows = query_all("""SELECT comment_id, video_id, author, published_at,
                       raw_text, cleaned_text, entities_json, opinions_json,
                       relations_json, processed_at, window_start, window_end
                       FROM enriched_comments WHERE comment_id = %s LIMIT 1""", [comment_id])
    if not rows:
        raise HTTPException(status_code=404, detail='Không tìm thấy bình luận')
    triplets = query_all("""SELECT entity, entity_type, aspect, aspect_confidence,
                          opinion_span, sentiment, sentiment_confidence,
                          relation_confidence, entity_start, entity_end,
                          opinion_start, opinion_end
                          FROM absa_aspects WHERE comment_id = %s
                          ORDER BY entity_start, opinion_start, aspect""", [comment_id])
    return {**rows[0], 'absa_triplets': triplets}


@app.get('/api/dashboard/comments-page')
def comments_page(f: Filters = Depends(get_filters), limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    where, p = base_comments(f)
    total = analytics_query(f'SELECT COUNT(*) AS total FROM enriched_comments c WHERE {where}', p)[0]['total']
    items = analytics_query(f'''SELECT c.comment_id, c.video_id, c.author, c.published_at,
                           c.raw_text, c.cleaned_text, c.entities_json, c.opinions_json,
                           c.relations_json FROM enriched_comments c WHERE {where}
                           ORDER BY c.published_at DESC NULLS LAST, c.comment_id
                           LIMIT %s OFFSET %s''', p + [limit, offset])
    return {'items': items, 'total': total, 'limit': limit, 'offset': offset, 'search_backend': 'elasticsearch' if f.search and f.search.strip() else 'postgresql'}


# Local-only crawler control. Only a validated YouTube video ID is passed to
# subprocess; never execute user input through a shell.
import re
import subprocess
import signal
import sys
import threading
from urllib.parse import urlparse, parse_qs
from fastapi import Request

_crawler_lock = threading.Lock()
_crawler_process = None
_crawler_log_handle = None
_crawler_video = None
_crawler_started_at = None
_pipeline_processes = {}
_pipeline_log_handles = {}
_run_state = None

def _read_log(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8', errors='replace') if path.exists() else ''
    except OSError:
        return ''

def _count_matches(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text))

def _pipeline_run_status():
    """Derive progress from this run's crawler, Spark and storage logs."""
    global _run_state
    if not _run_state:
        return None
    crawler_log = _read_log(ROOT / 'logs' / 'dashboard_crawler_internal.log')
    spark_log = _read_log(ROOT / 'logs' / 'dashboard_spark.log')
    storage_log = _read_log(ROOT / 'logs' / 'dashboard_storage.log')

    # Log timestamps are local time; run timestamps are UTC.
    from datetime import datetime
    cutoff = datetime.fromisoformat(_run_state['started_at']).astimezone().replace(tzinfo=None)
    def current_lines(text):
        lines = []
        for line in text.splitlines():
            try:
                stamp = datetime.strptime(line[:23], '%Y-%m-%d %H:%M:%S,%f')
            except ValueError:
                continue
            if stamp >= cutoff:
                lines.append(line)
        return '\n'.join(lines)
    spark_log = current_lines(spark_log)
    storage_log = current_lines(storage_log)
    # In continue mode the crawler is intentionally unbounded: count every
    # acknowledged comment since this run started instead of waiting for a
    # finite backfill POLL summary.
    first_poll = re.search(r'POLL video=.*? new=(\d+) sent=(\d+) failed=(\d+) pending=(\d+)', crawler_log)
    def ids(text, marker):
        return set(re.findall(r'\b' + marker + r"[^\n]*?comment_id='([^']+)'", text))
    if _run_state.get('mode') == 'continue':
        expected = ids(crawler_log, 'CRAWLER_ACK')
    else:
        prefix = crawler_log[:first_poll.start()] if first_poll else ''
        expected = ids(prefix, 'CRAWLER_ACK')
    filtered_ids = ids(spark_log, 'FILTERED_COMMENT') & expected
    skipped_ids = ids(spark_log, 'DEDUP_SKIP') & expected
    done_ids = ids(spark_log, 'AI_ENRICHED') & expected
    stored_ids = ids(storage_log, 'STORED') & expected
    failed_ids = (ids(spark_log, 'AI_OR_PUBLISH_FAILED') & expected) - done_ids - stored_ids
    storage_failed_ids = (ids(storage_log, 'STORAGE_FAILED') & expected) - stored_ids
    done_ids |= stored_ids
    skipped_ids -= done_ids | filtered_ids | failed_ids
    filtered_ids -= done_ids | failed_ids
    filtered, skipped = len(filtered_ids), len(skipped_ids)
    crawler_sent = len(expected)
    crawler_failed = int(first_poll[3]) if first_poll else 0
    spark_done, spark_failed = len(done_ids), len(failed_ids)
    stored, storage_failed = len(stored_ids), len(storage_failed_ids)
    target = int(_run_state.get('requested', 0))
    downstream_target = max(0, crawler_sent - filtered - skipped)
    failed = bool(crawler_failed or spark_failed or storage_failed)
    if _run_state.get('mode') == 'continue':
        # Continue mode has no fixed target and never completes while polling.
        crawler_alive = _crawler_process is not None and _crawler_process.poll() is None
        if failed:
            phase = 'warning'
        elif spark_done < downstream_target:
            phase = 'analyzing'
        elif stored < spark_done:
            phase = 'saving'
        else:
            phase = 'monitoring' if crawler_alive else 'stopped'
        complete = False
    else:
        crawler_ready = first_poll is not None and crawler_sent == int(first_poll[2])
        complete = (crawler_ready and int(first_poll[4]) == 0
                    and expected <= (filtered_ids | skipped_ids | failed_ids | stored_ids | storage_failed_ids))
        if complete and not failed:
            phase = 'completed'
        elif complete and failed:
            phase = 'warning'
        elif failed:
            phase = 'warning'
        elif not crawler_ready:
            phase = 'crawling'
        elif spark_done < downstream_target:
            phase = 'analyzing'
        else:
            phase = 'saving'
    return {
        **_run_state,
        'phase': phase,
        'crawler_sent': crawler_sent,
        'spark_processed': spark_done,
        'filtered_count': filtered,
        'skipped_duplicate_count': skipped,
        'spark_failed': spark_failed,
        'stored': stored,
        'storage_failed': storage_failed,
        'target': target,
        'downstream_target': downstream_target,
        'completed': complete and not failed,
        'finished': complete,
        'has_warning': failed,
    }

class CrawlRequest(BaseModel):
    url: str
    mode: str = 'continue'  # continue | restart
    backfill: int = 100
    interval: int = 60
    automate_pipeline: bool = True

def parse_video_id(value: str) -> str:
    value = value.strip()
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', value):
        return value
    if len(value) > 2048:
        raise HTTPException(422, 'Link quá dài')
    parsed = urlparse(value)
    host = (parsed.hostname or '').lower()
    if parsed.scheme not in ('http', 'https') or parsed.username or parsed.password:
        raise HTTPException(422, 'Chỉ chấp nhận link YouTube HTTPS/HTTP')
    if host in ('youtube.com', 'www.youtube.com', 'm.youtube.com'):
        if parsed.path == '/watch':
            candidate = parse_qs(parsed.query).get('v', [''])[0]
        elif parsed.path.startswith(('/shorts/', '/live/', '/embed/')):
            candidate = parsed.path.split('/')[2]
        else:
            candidate = ''
    elif host in ('youtu.be', 'www.youtu.be'):
        candidate = parsed.path.strip('/').split('/')[0]
    else:
        candidate = ''
    if not re.fullmatch(r'[A-Za-z0-9_-]{11}', candidate):
        raise HTTPException(422, 'Link hoặc video ID YouTube không hợp lệ')
    return candidate

def crawler_status():
    with _crawler_lock:
        process = _crawler_process
        return {
            'running': process is not None and process.poll() is None,
            'video_id': _crawler_video,
            'started_at': _crawler_started_at,
            'exit_code': process.poll() if process is not None else None,
            'pipeline': {name: {'running': proc.poll() is None, 'exit_code': proc.poll()} for name, proc in _pipeline_processes.items()},
        }

@app.get('/api/dashboard/crawler/status')
def get_crawler_status():
    status = crawler_status()
    path = ROOT / 'logs' / 'dashboard_crawler.log'
    if path.exists():
        with path.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 12000))
            tail = f.read().decode('utf-8', errors='replace')
        status['log_tail'] = '\n'.join(tail.splitlines()[-25:])
    else:
        status['log_tail'] = ''
    status['run'] = _pipeline_run_status()
    return status

def _start_pipeline_process(name: str, command: list[str], log_name: str):
    """Start a long-running local pipeline component once; keep its log open."""
    existing = _pipeline_processes.get(name)
    if existing is not None and existing.poll() is None:
        return existing
    (ROOT / 'logs').mkdir(exist_ok=True)
    handle = (ROOT / 'logs' / log_name).open('a', encoding='utf-8')
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
    try:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=handle, stderr=subprocess.STDOUT,
                                creationflags=flags)
    except OSError:
        handle.close()
        raise
    _pipeline_processes[name] = proc
    _pipeline_log_handles[name] = handle
    return proc


def _start_downstream_pipeline():
    """Start storage first, then continuous Spark, before starting the crawler."""
    py = sys.executable
    bootstrap = os.getenv('KAFKA_BOOTSTRAP_SERVERS', '127.0.0.1:19092')
    pg_port = os.getenv('POSTGRES_PORT', '5435')
    es_url = os.getenv('ELASTICSEARCH_URL', 'http://127.0.0.1:9200')
    storage = [py, '-X', 'utf8', str(ROOT / 'database' / 'storage_consumer.py'),
               '--pg-host', os.getenv('POSTGRES_HOST', '127.0.0.1'), '--pg-port', pg_port,
               '--pg-db', os.getenv('POSTGRES_DB', 'absa_gameshow'),
               '--pg-user', os.getenv('POSTGRES_USER', 'absa'),
               '--pg-password', os.getenv('POSTGRES_PASSWORD', 'absa_password'),
               '--bootstrap-servers', bootstrap, '--topic', 'enriched-comment',
               '--es-url', es_url, '--es-index', ES_INDEX, '--log-file', str(ROOT / 'logs' / 'dashboard_storage.log')]
    spark = [py, '-X', 'utf8', str(ROOT / 'streaming' / 'spark_streaming_absa.py'),
             '--bootstrap-servers', bootstrap, '--raw-topic', 'raw-comment',
             '--enriched-topic', 'enriched-comment', '--starting-offsets', 'earliest',
             '--ai-url', 'http://127.0.0.1:8001/predict',
             '--checkpoint-dir', str(ROOT / 'state' / 'spark_checkpoints' / 'dashboard_live'),
             '--preprocessed-output', str(ROOT / 'data' / 'cleaned' / 'dashboard_live.jsonl'),
             '--log-file', str(ROOT / 'logs' / 'dashboard_spark.log')]
    try:
        # Fresh per-run logs make progress counters attributable to this crawl.
        for log_name in ('dashboard_storage.log', 'dashboard_spark.log'):
            existing = _pipeline_processes.get('storage' if 'storage' in log_name else 'spark')
            if existing is None or existing.poll() is not None:
                (ROOT / 'logs' / log_name).write_text('', encoding='utf-8')
        _start_pipeline_process('storage', storage, 'dashboard_storage_process.log')
        # Give the consumer a moment to initialize its Kafka subscription before Spark emits.
        import time
        time.sleep(2)
        _start_pipeline_process('spark', spark, 'dashboard_spark_process.log')
    except OSError as exc:
        raise HTTPException(500, f'Không khởi động được pipeline downstream: {exc}') from exc


@app.post('/api/dashboard/crawler/start', status_code=202)
def start_crawler(body: CrawlRequest, request: Request):
    if request.client is None or request.client.host not in ('127.0.0.1', '::1'):
        raise HTTPException(403, 'Crawler control is available only from localhost')
    video_id = parse_video_id(body.url)
    if body.mode not in ('continue', 'restart'):
        raise HTTPException(422, 'mode phải là continue hoặc restart')
    if not (1 <= body.backfill <= 10000):
        raise HTTPException(422, 'Số bình luận phải từ 1 đến 10000')
    if not (30 <= body.interval <= 3600):
        raise HTTPException(422, 'Chu kỳ phải từ 30 đến 3600 giây')
    if not os.getenv('YOUTUBE_API_KEY'):
        raise HTTPException(400, 'Thiếu YOUTUBE_API_KEY trong file .env')
    script = ROOT / 'crawler' / 'youtube_stream_crawler.py'
    if not script.is_file():
        raise HTTPException(500, 'Không tìm thấy crawler/youtube_stream_crawler.py')
    global _crawler_process, _crawler_log_handle, _crawler_video, _crawler_started_at, _run_state
    with _crawler_lock:
        if _crawler_process is not None and _crawler_process.poll() is None:
            raise HTTPException(409, 'Đang thu thập một video khác. Hãy dừng trước khi chạy tác vụ mới.')
    from datetime import datetime, timezone
    # Restart mode resets only the selected video's crawler watermark and
    # allows its previously confirmed comment IDs to be processed again.
    if body.mode == 'restart':
        state_path = ROOT / 'state' / 'dashboard_crawler_state.json'
        selected_ids = set()
        if state_path.exists():
            try:
                crawler_state = json.loads(state_path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise HTTPException(500, f'Không đọc được Crawler State: {exc}') from exc
            selected_ids = set(crawler_state.get(video_id, {}).get('seen', []))
            crawler_state.pop(video_id, None)
            state_path.write_text(json.dumps(crawler_state, ensure_ascii=False, indent=2), encoding='utf-8')

        # Spark's confirmed file is the persistent dedup ledger. Remove only
        # IDs remembered for this video; preserve other videos' history.
        confirmed_path = ROOT / 'data' / 'cleaned' / 'dashboard_live.confirmed.jsonl'
        if confirmed_path.exists() and selected_ids:
            kept = []
            for line in confirmed_path.read_text(encoding='utf-8', errors='replace').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get('comment_id') not in selected_ids:
                    kept.append(json.dumps(row, ensure_ascii=False))
            confirmed_path.write_text(('\n'.join(kept) + '\n') if kept else '', encoding='utf-8')

        # A fresh Spark checkpoint is required so its stateful Kafka dedup
        # operator does not suppress the selected video's old comment IDs.
        spark_proc = _pipeline_processes.get('spark')
        if spark_proc is not None and spark_proc.poll() is None:
            spark_proc.terminate()
            try:
                spark_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                spark_proc.kill()
                spark_proc.wait(timeout=5)
        checkpoint = ROOT / 'state' / 'spark_checkpoints' / 'dashboard_live'
        if checkpoint.exists():
            shutil.rmtree(checkpoint)

    run_started = datetime.now(timezone.utc).isoformat()
    _run_state = {
        'video_id': video_id,
        'requested': body.backfill if body.mode == 'restart' else 0,
        'mode': body.mode,
        'started_at': run_started,
        'run_id': run_started,
    }
    if body.automate_pipeline:
        _start_downstream_pipeline()
    with _crawler_lock:
        if _crawler_process is not None and _crawler_process.poll() is None:
            raise HTTPException(409, 'Đang thu thập một video khác. Hãy dừng trước khi chạy tác vụ mới.')
        if _crawler_log_handle is not None:
            _crawler_log_handle.close()
            _crawler_log_handle = None
        (ROOT / 'logs').mkdir(exist_ok=True)
        (ROOT / 'state').mkdir(exist_ok=True)
        log_path = ROOT / 'logs' / 'dashboard_crawler.log'
        log_path.write_text('', encoding='utf-8')
        (ROOT / 'logs' / 'dashboard_crawler_internal.log').write_text('', encoding='utf-8')
        _crawler_log_handle = log_path.open('a', encoding='utf-8')
        cmd = [sys.executable, '-X', 'utf8', str(script), '--video-id', video_id,
               '--backfill', str(body.backfill if body.mode == 'restart' else 0),
               '--backfill-order', 'time', '--interval', str(body.interval),
               '--bootstrap-servers', os.getenv('KAFKA_BOOTSTRAP_SERVERS', '127.0.0.1:19092'),
               '--state-file', str(ROOT / 'state' / 'dashboard_crawler_state.json'),
               '--log-file', str(ROOT / 'logs' / 'dashboard_crawler_internal.log')]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
        try:
            _crawler_process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                stdout=_crawler_log_handle, stderr=subprocess.STDOUT,
                                                creationflags=flags)
        except OSError as exc:
            _crawler_log_handle.close()
            _crawler_log_handle = None
            raise HTTPException(500, f'Không khởi động được Crawler: {exc}') from exc
        _crawler_video = video_id
        _crawler_started_at = datetime.now(timezone.utc).isoformat()
    return crawler_status()

@app.post('/api/dashboard/crawler/stop')
def stop_crawler(request: Request):
    if request.client is None or request.client.host not in ('127.0.0.1', '::1'):
        raise HTTPException(403, 'Crawler control is available only from localhost')
    with _crawler_lock:
        process = _crawler_process
        if process is None or process.poll() is not None:
            return {'running': False, 'message': 'Không có Crawler đang chạy'}
        try:
            if os.name == 'nt':
                import signal
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
        except (OSError, ValueError):
            process.terminate()
    return {'running': False, 'message': 'Đã gửi yêu cầu dừng; chờ Crawler lưu trạng thái'}


@app.post('/api/dashboard/pipeline/stop')
def stop_pipeline(request: Request):
    if request.client is None or request.client.host not in ('127.0.0.1', '::1'):
        raise HTTPException(403, 'Pipeline control is available only from localhost')
    stopped = []
    # Stop crawler first, then Spark and Storage Consumer.
    with _crawler_lock:
        proc = _crawler_process
        if proc is not None and proc.poll() is None:
            try:
                if os.name == 'nt':
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.terminate()
                stopped.append('crawler')
            except Exception:
                proc.terminate()
    for name in ('spark', 'storage'):
        proc = _pipeline_processes.get(name)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            stopped.append(name)
    return {'stopped': stopped, 'message': 'Đã gửi yêu cầu dừng các tiến trình pipeline'}


@app.get('/api/dashboard/entity-comparison')
def entity_comparison(entity_a: str, entity_b: str, entity_group: str,
                      video_id: str | None = None, start_date: date | None = None,
                      end_date: date | None = None):
    if entity_a == entity_b or entity_group not in GROUPS.values():
        raise HTTPException(422, 'Choose two different entities of the same type')
    if start_date and end_date and start_date > end_date:
        raise HTTPException(422, 'Invalid date range')
    _, catalog = dictionary_data()
    names = {r['value'] for r in catalog if r['entity_type'] == entity_group}
    if not {entity_a, entity_b} <= names:
        raise HTTPException(422, 'Unknown entity in selected group')
    result = []
    for name in (entity_a, entity_b):
        f = Filters(entity=name, entity_group=entity_group, video_id=video_id,
                    start_date=start_date, end_date=end_date)
        result.append({'name': name, 'overview': overview(f), 'sentiments': sentiments(f),
                       'aspects': aspect_sentiments(f), 'timeline': sentiment_timeline(f),
                       'comments': comments_page(f, 5, 0)['items']})
    return {'entities': result}
