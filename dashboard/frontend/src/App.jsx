import { useCallback, useEffect, useMemo, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, PieChart, Pie, Cell, LineChart, Line, Legend } from 'recharts';
import { MessageSquare, Layers, Video, Users, RefreshCw, Search, Activity, FilterX, ChevronLeft, ChevronRight } from 'lucide-react';
import './App.css';

const API = '/api/dashboard';
const SENTIMENT_COLORS = { POS: '#10b981', NEG: '#ef4444', NEU: '#f59e0b' };
const initialFilters = { video_id: '', entity: '', aspect: '', sentiment: '', start_date: '', end_date: '' };
const initialOverview = { total_comments: 0, total_aspects: 0, total_videos: 0, total_entities: 0 };
const numeric = (rows) => rows.map(row => Object.fromEntries(Object.entries(row).map(([key, value]) => ['count', 'total', 'total_aspects', 'comments', 'POS', 'NEG', 'NEU'].includes(key) ? [key, Number(value || 0)] : [key, value])));
const fmt = value => Number(value || 0).toLocaleString('vi-VN');
const dateLabel = value => value ? new Date(`${value}T00:00:00`).toLocaleDateString('vi-VN') : '—';

function StatCard({ title, value, Icon }) {
  return <div className="stat-card"><div className="stat-icon"><Icon size={22}/></div><div><p className="stat-label">{title}</p><h2>{fmt(value)}</h2></div></div>;
}
function ChartCard({ title, children, hint }) {
  return <section className="chart-card"><div className="chart-heading"><h3>{title}</h3>{hint && <small>{hint}</small>}</div>{children}</section>;
}
function Empty({ children = 'Chưa có dữ liệu phù hợp với bộ lọc' }) { return <p className="empty">{children}</p>; }
function SentimentBars({ data, dataKey = 'name', vertical = true }) {
  if (!data.length) return <Empty/>;
  return <ResponsiveContainer width="100%" height={Math.max(270, Math.min(480, data.length * 35 + 65))}>
    <BarChart data={data} layout={vertical ? 'vertical' : 'horizontal'} margin={{ left: 8, right: 10 }}>
      <CartesianGrid strokeDasharray="3 3" stroke="#edf1f7"/>
      {vertical ? <><XAxis type="number" allowDecimals={false}/><YAxis dataKey={dataKey} type="category" width={115} tick={{ fontSize: 11 }}/></> : <><XAxis dataKey={dataKey} tick={{ fontSize: 11 }}/><YAxis allowDecimals={false}/></>}
      <Tooltip/><Legend/>
      {['POS', 'NEG', 'NEU'].map(s => <Bar key={s} dataKey={s} stackId="sentiment" fill={SENTIMENT_COLORS[s]}/>)}
    </BarChart>
  </ResponsiveContainer>;
}
function FilterSelect({ label, value, onChange, options }) {
  return <label className="filter-field"><span>{label}</span><select value={value} onChange={e => onChange(e.target.value)}><option value="">Tất cả</option>{options.map(item => <option key={item.value} value={item.value}>{item.label}</option>)}</select></label>;
}
function App() {
  const [filters, setFilters] = useState(initialFilters);
  const [searchText, setSearchText] = useState('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [refreshKey, setRefreshKey] = useState(0);
  const [options, setOptions] = useState({ videos: [], entities: [], aspects: [] });
  const [data, setData] = useState({ overview: initialOverview, sentiments: [], aspects: [], entities: [], trends: [], entitySentiments: [], aspectSentiments: [], timeline: [], videos: [], comments: { items: [], total: 0 } });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const limit = 20;
  const params = useMemo(() => {
    const p = new URLSearchParams();
    Object.entries({ ...filters, search }).forEach(([key, value]) => { if (value) p.set(key, value); });
    return p.toString();
  }, [filters, search]);
  const updateFilter = (key, value) => { setFilters(current => ({ ...current, [key]: value })); setPage(0); };
  const resetFilters = () => { setFilters(initialFilters); setSearchText(''); setSearch(''); setPage(0); };
  const load = useCallback(async (signal) => {
    setLoading(true); setError('');
    try {
      const endpoints = {
        overview: 'overview', sentiments: 'sentiments', aspects: 'aspects', entities: 'entities', trends: 'trends',
        entitySentiments: 'entity-sentiments', aspectSentiments: 'aspect-sentiments', timeline: 'sentiment-timeline',
        videos: 'video-comparison', comments: `comments-page`,
      };
      const pairs = await Promise.all(Object.entries(endpoints).map(async ([key, endpoint]) => {
        const query = new URLSearchParams(params);
        if (key === 'comments') { query.set('limit', String(limit)); query.set('offset', String(page * limit)); }
        const response = await fetch(`${API}/${endpoint}?${query}`, { signal });
        if (!response.ok) throw new Error(`${endpoint}: HTTP ${response.status}`);
        return [key, await response.json()];
      }));
      if (!signal.aborted) {
        const result = Object.fromEntries(pairs);
        Object.keys(result).forEach(key => { if (Array.isArray(result[key])) result[key] = numeric(result[key]); });
        setData(result);
      }
    } catch (err) { if (err.name !== 'AbortError') setError(err.message || 'Không thể tải dữ liệu'); }
    finally { if (!signal.aborted) setLoading(false); }
  }, [params, page]);
  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load, refreshKey]);
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API}/options`, { signal: controller.signal }).then(r => { if (!r.ok) throw Error('Không tải được bộ lọc'); return r.json(); }).then(setOptions).catch(() => {});
    return () => controller.abort();
  }, [refreshKey]);
  const { overview, sentiments, aspects, entities, trends, entitySentiments, aspectSentiments, timeline, videos, comments } = data;
  const totalPages = Math.max(1, Math.ceil(Number(comments.total || 0) / limit));
  return <div className="app-shell">
    <aside className="sidebar"><div className="brand"><Activity size={25}/><span>GameShow ABSA</span></div><div className="nav-item active"><Layers size={19}/><span>Dashboard</span></div><div className="sidebar-bottom">Entity-Centric ABSA<small>Big Data Analytics Platform</small></div></aside>
    <main className="main-content">
      <header className="page-header"><div><p className="eyebrow">ANALYTICS OVERVIEW</p><h1>Game Show Sentiment Dashboard</h1><p className="subtitle">Phân tích bình luận YouTube bằng Spark và PhoBERT</p></div><button className="refresh-btn" onClick={() => setRefreshKey(k => k + 1)} disabled={loading}><RefreshCw size={17}/>{loading ? 'Đang tải...' : 'Làm mới'}</button></header>
      {error && <div className="error-message">Không thể tải Dashboard API: {error}</div>}
      <section className="filter-card"><div className="filter-header"><h3>Bộ lọc phân tích</h3><button className="clear-btn" onClick={resetFilters}><FilterX size={16}/> Xóa bộ lọc</button></div><div className="filter-grid">
        <FilterSelect label="Video" value={filters.video_id} onChange={v => updateFilter('video_id', v)} options={options.videos}/>
        <FilterSelect label="Nghệ sĩ / Entity" value={filters.entity} onChange={v => updateFilter('entity', v)} options={options.entities}/>
        <FilterSelect label="Khía cạnh" value={filters.aspect} onChange={v => updateFilter('aspect', v)} options={options.aspects}/>
        <FilterSelect label="Cảm xúc" value={filters.sentiment} onChange={v => updateFilter('sentiment', v)} options={[{ value: 'POS', label: 'Tích cực (POS)' }, { value: 'NEG', label: 'Tiêu cực (NEG)' }, { value: 'NEU', label: 'Trung lập (NEU)' }]}/>
        <label className="filter-field"><span>Từ ngày</span><input type="date" value={filters.start_date} max={filters.end_date || undefined} onChange={e => updateFilter('start_date', e.target.value)}/></label>
        <label className="filter-field"><span>Đến ngày</span><input type="date" value={filters.end_date} min={filters.start_date || undefined} onChange={e => updateFilter('end_date', e.target.value)}/></label>
      </div></section>
      <div className="stats-grid"><StatCard title="Bình luận phù hợp" value={overview.total_comments} Icon={MessageSquare}/><StatCard title="ABSA Triplets" value={overview.total_aspects} Icon={Layers}/><StatCard title="Video" value={overview.total_videos} Icon={Video}/><StatCard title="Entities" value={overview.total_entities} Icon={Users}/></div>
      <div className="charts-grid">
        <ChartCard title="Phân bố cảm xúc" hint="Đếm theo ABSA triplets">{sentiments.length ? <ResponsiveContainer width="100%" height={270}><PieChart><Pie data={sentiments} dataKey="count" nameKey="sentiment" cx="50%" cy="50%" outerRadius={90} label>{sentiments.map((s, i) => <Cell key={i} fill={SENTIMENT_COLORS[s.sentiment] || '#6366f1'}/>)}</Pie><Tooltip/><Legend/></PieChart></ResponsiveContainer> : <Empty/>}</ChartCard>
        <ChartCard title="Cảm xúc theo nghệ sĩ / Entity" hint="POS / NEG / NEU"><SentimentBars data={entitySentiments}/></ChartCard>
        <ChartCard title="Cảm xúc theo khía cạnh" hint="VOCAL, DANCE, PERFORMANCE..."><SentimentBars data={aspectSentiments}/></ChartCard>
        <ChartCard title="So sánh cảm xúc theo video" hint="Số lượt đánh giá ABSA"><SentimentBars data={videos} dataKey="video_id"/></ChartCard>
        <ChartCard title="Xu hướng cảm xúc theo thời gian" hint="Theo ngày đăng bình luận">{timeline.length ? <ResponsiveContainer width="100%" height={280}><LineChart data={timeline}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="date" tickFormatter={dateLabel} tick={{ fontSize: 11 }}/><YAxis allowDecimals={false}/><Tooltip labelFormatter={dateLabel}/><Legend/>{['POS','NEG','NEU'].map(s => <Line key={s} type="monotone" dataKey={s} stroke={SENTIMENT_COLORS[s]} strokeWidth={2} dot={false}/>)}</LineChart></ResponsiveContainer> : <Empty/>}</ChartCard>
        <ChartCard title="Số bình luận theo thời gian" hint="Đếm bình luận duy nhất">{trends.length ? <ResponsiveContainer width="100%" height={280}><LineChart data={trends}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="date" tickFormatter={dateLabel} tick={{ fontSize: 11 }}/><YAxis allowDecimals={false}/><Tooltip labelFormatter={dateLabel}/><Line type="monotone" dataKey="count" stroke="#6366f1" strokeWidth={3} dot={false}/></LineChart></ResponsiveContainer> : <Empty/>}</ChartCard>
      </div>
      <section className="comments-card"><div className="table-header"><div><h3>Khám phá bình luận YouTube</h3><p className="table-subtitle">{fmt(comments.total)} bình luận phù hợp · Tìm kiếm trên toàn bộ PostgreSQL</p></div><form className="search-box" onSubmit={e => { e.preventDefault(); setPage(0); setSearch(searchText.trim()); }}><Search size={17}/><input placeholder="Nội dung, tác giả, video..." value={searchText} onChange={e => setSearchText(e.target.value)}/><button type="submit">Tìm</button></form></div>
        <div className="table-scroll"><table><thead><tr><th>Comment ID</th><th>Tác giả</th><th>Nội dung</th><th>Video</th><th>Ngày đăng</th><th>Phân tích AI</th></tr></thead><tbody>{comments.items.map(comment => <tr key={comment.comment_id}><td className="id-cell" title={comment.comment_id}>{comment.comment_id}</td><td>{comment.author || 'Không rõ'}</td><td className="comment-text">{comment.raw_text || comment.cleaned_text}</td><td className="id-cell">{comment.video_id}</td><td>{comment.published_at ? new Date(comment.published_at).toLocaleDateString('vi-VN') : '—'}</td><td>{(comment.entities_json || []).length} entities · {(comment.opinions_json || []).length} opinions</td></tr>)}{!comments.items.length && <tr><td colSpan="6" className="empty">Không có bình luận phù hợp</td></tr>}</tbody></table></div>
        <div className="pagination"><span>Trang {page + 1}/{totalPages} · {fmt(comments.total)} bình luận</span><div><button disabled={page === 0 || loading} onClick={() => setPage(p => Math.max(0, p - 1))}><ChevronLeft size={16}/> Trước</button><button disabled={page + 1 >= totalPages || loading} onClick={() => setPage(p => p + 1)}>Sau <ChevronRight size={16}/></button></div></div>
      </section>
    </main>
  </div>;
}
export default App;
