"""Read-only analytics API for the Game Show Entity-Centric ABSA dashboard."""
import os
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
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_methods=['GET'], allow_headers=['*'])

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

# Filters are defined on comments, with EXISTS for triplet filters to avoid
# multiplying comment counts when one comment contains several ABSA triplets.
def where_comments(video_id=None, entity=None, aspect=None, sentiment=None, start_date=None, end_date=None, search=None):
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
    if search:
        clauses.append("(COALESCE(c.raw_text, '') ILIKE %s OR COALESCE(c.cleaned_text, '') ILIKE %s OR COALESCE(c.author, '') ILIKE %s OR c.video_id ILIKE %s)")
        params.extend([f'%{search}%'] * 4)
    if entity or aspect or sentiment:
        parts = ['a.comment_id = c.comment_id']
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
def where_triplets(entity=None, aspect=None, sentiment=None):
    clauses = ['TRUE']
    params = []
    for column, value in [('entity', entity), ('aspect', aspect), ('sentiment', sentiment)]:
        if value:
            clauses.append(f'a.{column} = %s')
            params.append(value)
    return ' AND '.join(clauses), params

from fastapi import Depends
from pydantic import BaseModel

class Filters(BaseModel):
    video_id: str | None = None
    entity: str | None = None
    aspect: str | None = None
    sentiment: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    search: str | None = None

def get_filters(
    video_id: str | None = None, entity: str | None = None,
    aspect: str | None = None, sentiment: str | None = None,
    start_date: date | None = None, end_date: date | None = None,
    search: str | None = Query(default=None, max_length=200),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(status_code=422, detail='start_date must not exceed end_date')
    return Filters(video_id=video_id, entity=entity, aspect=aspect, sentiment=sentiment,
                   start_date=start_date, end_date=end_date, search=search)

def base_comments(f):
    return where_comments(**f.model_dump())

def base_triplets(f):
    # Restrict to the selected comment universe, plus filters on the ABSA rows.
    comment_where, cp = base_comments(f)
    triplet_where, ap = where_triplets(f.entity, f.aspect, f.sentiment)
    return f'JOIN enriched_comments c ON c.comment_id = a.comment_id WHERE ({comment_where}) AND ({triplet_where})', cp + ap

@app.get('/health')
def health():
    return {'status': 'ok', 'database': query_all('SELECT 1 AS connected')[0]['connected'] == 1}

@app.get('/api/dashboard/options')
def options():
    return {
        'videos': query_all('SELECT video_id AS value, video_id AS label FROM enriched_comments GROUP BY video_id ORDER BY video_id'),
        'entities': query_all('SELECT entity AS value, entity AS label FROM absa_aspects WHERE entity IS NOT NULL AND entity <> \'\' GROUP BY entity ORDER BY COUNT(*) DESC, entity LIMIT 300'),
        'aspects': query_all('SELECT aspect AS value, aspect AS label FROM absa_aspects WHERE aspect IS NOT NULL GROUP BY aspect ORDER BY COUNT(*) DESC, aspect'),
    }

@app.get('/api/dashboard/overview')
def overview(f: Filters = Depends(get_filters)):
    where, params = base_comments(f)
    result = query_all(f'''SELECT COUNT(*) AS total_comments, COUNT(DISTINCT c.video_id) AS total_videos
                            FROM enriched_comments c WHERE {where}''', params)[0]
    join, p = base_triplets(f)
    absa = query_all(f'''SELECT COUNT(*) AS total_aspects, COUNT(DISTINCT a.entity) AS total_entities
                         FROM absa_aspects a {join}''', p)[0]
    return {**result, **absa}

@app.get('/api/dashboard/sentiments')
def sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT a.sentiment AS sentiment, COUNT(*) AS count FROM absa_aspects a {join}
                         GROUP BY a.sentiment ORDER BY count DESC''', p)

@app.get('/api/dashboard/aspects')
def aspects(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT a.aspect AS aspect, COUNT(*) AS count FROM absa_aspects a {join}
                         GROUP BY a.aspect ORDER BY count DESC LIMIT 20''', p)

@app.get('/api/dashboard/entities')
def entities(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT a.entity AS entity, COUNT(*) AS count FROM absa_aspects a {join}
                         AND a.entity IS NOT NULL GROUP BY a.entity ORDER BY count DESC LIMIT 20''', p)

@app.get('/api/dashboard/trends')
def trends(f: Filters = Depends(get_filters)):
    where, p = base_comments(f)
    return query_all(f'''SELECT DATE(c.published_at) AS date, COUNT(*) AS count FROM enriched_comments c
                         WHERE {where} AND c.published_at IS NOT NULL
                         GROUP BY DATE(c.published_at) ORDER BY date''', p)

@app.get('/api/dashboard/sentiment-timeline')
def sentiment_timeline(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT DATE(a.published_at) AS date,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU"
                         FROM absa_aspects a {join} AND a.published_at IS NOT NULL
                         GROUP BY DATE(a.published_at) ORDER BY date''', p)

@app.get('/api/dashboard/entity-sentiments')
def entity_sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT a.entity AS name,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU",
                         COUNT(*) AS total FROM absa_aspects a {join} AND a.entity IS NOT NULL
                         GROUP BY a.entity ORDER BY total DESC LIMIT 12''', p)

@app.get('/api/dashboard/aspect-sentiments')
def aspect_sentiments(f: Filters = Depends(get_filters)):
    join, p = base_triplets(f)
    return query_all(f'''SELECT a.aspect AS name,
                         COUNT(*) FILTER (WHERE a.sentiment = 'POS') AS "POS",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEG') AS "NEG",
                         COUNT(*) FILTER (WHERE a.sentiment = 'NEU') AS "NEU",
                         COUNT(*) AS total FROM absa_aspects a {join}
                         GROUP BY a.aspect ORDER BY total DESC LIMIT 12''', p)

@app.get('/api/dashboard/video-comparison')
def video_comparison(f: Filters = Depends(get_filters)):
    where, p = base_comments(f)
    # Aggregate comments and triplets independently to prevent double counting.
    triplet_where, tp = where_triplets(f.entity, f.aspect, f.sentiment)
    return query_all(f'''WITH filtered AS (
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

@app.get('/api/dashboard/comments-page')
def comments_page(f: Filters = Depends(get_filters), limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    where, p = base_comments(f)
    total = query_all(f'SELECT COUNT(*) AS total FROM enriched_comments c WHERE {where}', p)[0]['total']
    items = query_all(f'''SELECT c.comment_id, c.video_id, c.author, c.published_at,
                           c.raw_text, c.cleaned_text, c.entities_json, c.opinions_json,
                           c.relations_json FROM enriched_comments c WHERE {where}
                           ORDER BY c.published_at DESC NULLS LAST, c.comment_id
                           LIMIT %s OFFSET %s''', p + [limit, offset])
    return {'items': items, 'total': total, 'limit': limit, 'offset': offset}
