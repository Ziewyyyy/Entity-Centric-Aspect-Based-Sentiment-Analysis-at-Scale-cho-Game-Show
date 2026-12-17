import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  Legend,
} from "recharts";
import {
  MessageSquare,
  Layers,
  Video,
  Users,
  RefreshCw,
  Search,
  Activity,
  FilterX,
  ChevronLeft,
  ChevronRight,
  Link2,
  Square,
  Play,
  Eye,
  X,
  ChevronDown,
} from "lucide-react";
import "./App.css";

const API = "/api/dashboard";
const SENTIMENT_COLORS = { POS: "#10b981", NEG: "#ef4444", NEU: "#f59e0b" };
const initialFilters = {
  video_id: "",
  entity: "",
  entity_group: "",
  aspect: "",
  sentiment: "",
  start_date: "",
  end_date: "",
};
const ENTITY_GROUPS = [
  { value: "ARTIST", label: "Nghệ sĩ" },
  { value: "TEAM", label: "Đội nhóm" },
  { value: "PERFORMANCE", label: "Bài hát / Tiết mục" },
  { value: "SHOW", label: "Chương trình" },
  { value: "UNKNOWN", label: "Ngoài dictionary / chưa khớp" },
];
const initialOverview = {
  total_comments: 0,
  total_aspects: 0,
  total_videos: 0,
  total_entities: 0,
};
const numeric = (rows) =>
  rows.map((row) =>
    Object.fromEntries(
      Object.entries(row).map(([key, value]) =>
        [
          "count",
          "total",
          "total_aspects",
          "comments",
          "POS",
          "NEG",
          "NEU",
        ].includes(key)
          ? [key, Number(value || 0)]
          : [key, value],
      ),
    ),
  );
const fmt = (value) => Number(value || 0).toLocaleString("vi-VN");
const dateLabel = (value) =>
  value ? new Date(`${value}T00:00:00`).toLocaleDateString("vi-VN") : "—";

function StatCard({ title, value, Icon }) {
  return (
    <div className="stat-card">
      <div className="stat-icon">
        <Icon size={22} />
      </div>
      <div>
        <p className="stat-label">{title}</p>
        <h2>{fmt(value)}</h2>
      </div>
    </div>
  );
}
function ChartCard({ title, children, hint }) {
  return (
    <section className="chart-card">
      <div className="chart-heading">
        <h3>{title}</h3>
        {hint && <small>{hint}</small>}
      </div>
      {children}
    </section>
  );
}
function Empty({ children = "Chưa có dữ liệu phù hợp với bộ lọc" }) {
  return <p className="empty">{children}</p>;
}
function SentimentBars({ data, dataKey = "name", vertical = true }) {
  if (!data.length) return <Empty />;
  return (
    <ResponsiveContainer
      width="100%"
      height={Math.max(270, Math.min(480, data.length * 35 + 65))}
    >
      <BarChart
        data={data}
        layout={vertical ? "vertical" : "horizontal"}
        margin={{ left: 8, right: 10 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#edf1f7" />
        {vertical ? (
          <>
            <XAxis type="number" allowDecimals={false} />
            <YAxis
              dataKey={dataKey}
              type="category"
              width={115}
              tick={{ fontSize: 11 }}
            />
          </>
        ) : (
          <>
            <XAxis dataKey={dataKey} tick={{ fontSize: 11 }} />
            <YAxis allowDecimals={false} />
          </>
        )}
        <Tooltip />
        <Legend />
        {["POS", "NEG", "NEU"].map((s) => (
          <Bar
            key={s}
            dataKey={s}
            stackId="sentiment"
            fill={SENTIMENT_COLORS[s]}
          />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
function FilterSelect({ label, value, onChange, options }) {
  return (
    <label className="filter-field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Tất cả</option>
        {options.map((item) => (
          <option key={item.value} value={item.value}>
            {item.label}
          </option>
        ))}
      </select>
    </label>
  );
}

const COMPARE_ASPECTS = [
  "VOCAL",
  "DANCE",
  "PERFORMANCE",
  "VISUAL",
  "PERSONALITY",
  "INTERACTION",
  "CONTENT",
  "PRODUCTION",
  "EDITING",
  "GENERAL",
  "POPULARITY",
  "AWARD_RESULT",
];
const pct = (n, d) => (d ? Math.round((1000 * Number(n || 0)) / d) / 10 : null);
const showPct = (v) => (v == null ? "—" : `${v}%`);
function EntityComparison({ options, refreshKey, openCommentDetail }) {
  const [group, setGroup] = useState("ARTIST");
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [video, setVideo] = useState("");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const choices = options.entities.filter((e) => e.entity_type === group);
  useEffect(() => {
    setResult(null);
    setError("");
    setBusy(false);
    if (!a || !b || a === b || (start && end && start > end)) return;
    const controller = new AbortController();
    const q = new URLSearchParams({
      entity_a: a,
      entity_b: b,
      entity_group: group,
    });
    if (video) q.set("video_id", video);
    if (start) q.set("start_date", start);
    if (end) q.set("end_date", end);
    setBusy(true);
    fetch(`${API}/entity-comparison?${q}`, { signal: controller.signal })
      .then(async (r) => {
        const payload = await r.json();
        if (!r.ok)
          throw Error(
            typeof payload.detail === "string"
              ? payload.detail
              : `HTTP ${r.status}`,
          );
        return payload;
      })
      .then((r) => {
        if (!controller.signal.aborted) setResult(r.entities);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setBusy(false);
      });
    return () => controller.abort();
  }, [a, b, group, video, start, end, revision, refreshKey]);
  const count = (e, s) =>
    Number(e.sentiments.find((x) => x.sentiment === s)?.count || 0);
  const rate = (e, s) => pct(count(e, s), e.overview.total_aspects);
  const aspect = (e, k) => e.aspects.find((x) => x.name === k) || {};
  const colors = ["#5b45d6", "#0891b2"];
  const bars = (rows, percent = false, key = "name") => (
    <ResponsiveContainer width="100%" height={320}>
      <BarChart data={rows}>
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis dataKey={key} tick={{ fontSize: 10 }} />
        <YAxis
          domain={percent ? [0, 100] : [0, "auto"]}
          unit={percent ? "%" : ""}
        />
        <Tooltip />
        <Legend />
        <Bar dataKey="A" name={result[0].name} fill={colors[0]} />
        <Bar dataKey="B" name={result[1].name} fill={colors[1]} />
      </BarChart>
    </ResponsiveContainer>
  );
  return (
    <section className="compare-page">
      <header className="page-header">
        <div>
          <h1>So sánh hai Entity</h1>
          <p className="subtitle">So sánh đánh giá ABSA từ PostgreSQL</p>
        </div>
        <button
          className="refresh-btn"
          onClick={() => setRevision((v) => v + 1)}
          disabled={busy}
        >
          <RefreshCw size={17} /> Làm mới
        </button>
      </header>
      <section className="filter-card">
        <div className="filter-grid">
          <label className="filter-field">
            Nhóm thực thể
            <select
              value={group}
              onChange={(e) => {
                setGroup(e.target.value);
                setA("");
                setB("");
              }}
            >
              {ENTITY_GROUPS.filter((x) => x.value !== "UNKNOWN").map((x) => (
                <option key={x.value} value={x.value}>
                  {x.label}
                </option>
              ))}
            </select>
          </label>
          {[
            [a, setA, b, "Entity A"],
            [b, setB, a, "Entity B"],
          ].map(([value, set, other, label]) => (
            <label className="filter-field" key={label}>
              {label}
              <select value={value} onChange={(e) => set(e.target.value)}>
                <option value="">Chọn thực thể</option>
                {choices.map((x) => (
                  <option
                    key={x.value}
                    value={x.value}
                    disabled={x.value === other}
                  >
                    {x.label} ({x.count})
                  </option>
                ))}
              </select>
            </label>
          ))}
          <FilterSelect
            label="Video"
            value={video}
            onChange={setVideo}
            options={options.videos}
          />
          <label className="filter-field">
            Từ ngày
            <input
              type="date"
              value={start}
              max={end || undefined}
              onChange={(e) => setStart(e.target.value)}
            />
          </label>
          <label className="filter-field">
            Đến ngày
            <input
              type="date"
              value={end}
              min={start || undefined}
              onChange={(e) => setEnd(e.target.value)}
            />
          </label>
        </div>
      </section>
      {error && <div className="error-message">{error}</div>}
      {busy && <Empty>Đang tải dữ liệu...</Empty>}
      {!result && !busy && !error && (
        <Empty>Chọn hai thực thể cùng loại và khoảng thời gian hợp lệ.</Empty>
      )}
      {result && (
        <>
          <div className="compare-metric-grid">
            {result.map((e, i) => (
              <article
                className="compare-metric-card"
                key={e.name}
                style={{ borderTop: `4px solid ${colors[i]}` }}
              >
                <h2>{e.name}</h2>
                <div className="compare-metrics">
                  {[
                    ["Bình luận có ABSA", fmt(e.overview.total_comments)],
                    ["ABSA Triplets", fmt(e.overview.total_aspects)],
                    ["Tích cực", showPct(rate(e, "POS"))],
                    ["Tiêu cực", showPct(rate(e, "NEG"))],
                    ["Trung lập", showPct(rate(e, "NEU"))],
                  ].map(([label, value]) => (
                    <div key={label}>
                      <small>{label}</small>
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>
                {!e.overview.total_aspects && (
                  <p className="subtitle">Chưa có đánh giá trong bộ lọc này.</p>
                )}
              </article>
            ))}
          </div>
          <div className="charts-grid">
            <ChartCard
              title="Phân bố cảm xúc (%)"
              hint="Tỷ lệ trên tổng ABSA triplets"
            >
              {bars(
                ["POS", "NEU", "NEG"].map((s) => ({
                  name: s,
                  A: rate(result[0], s),
                  B: rate(result[1], s),
                })),
                true,
              )}
            </ChartCard>
            <ChartCard title="Số lượt đánh giá theo cảm xúc">
              {bars(
                ["POS", "NEU", "NEG"].map((s) => ({
                  name: s,
                  A: count(result[0], s),
                  B: count(result[1], s),
                })),
              )}
            </ChartCard>
          </div>
          <ChartCard
            title="So sánh 12 khía cạnh"
            hint="Tỷ lệ tích cực; dấu — nghĩa là không có dữ liệu"
          >
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Aspect</th>
                    {result.map((e) => (
                      <th key={e.name}>{e.name} · POS / NEG / NEU</th>
                    ))}
                    <th>Chênh lệch POS (A − B)</th>
                  </tr>
                </thead>
                <tbody>
                  {COMPARE_ASPECTS.map((k) => {
                    const x = result.map((e) => aspect(e, k));
                    const r = x.map((v) => pct(v.POS, v.total));
                    return (
                      <tr key={k}>
                        <td>{k}</td>
                        {x.map((v, i) => (
                          <td key={i}>
                            {fmt(v.POS)} / {fmt(v.NEG)} / {fmt(v.NEU)} ·{" "}
                            {showPct(r[i])}
                          </td>
                        ))}
                        <td>
                          {r.some((v) => v == null)
                            ? "—"
                            : `${(r[0] - r[1]).toFixed(1)} điểm %`}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </ChartCard>
          <ChartCard title="Xu hướng tỷ lệ tích cực theo ngày">
            <ResponsiveContainer width="100%" height={300}>
              <LineChart
                data={[
                  ...new Set(
                    result.flatMap((e) => e.timeline.map((t) => t.date)),
                  ),
                ]
                  .sort()
                  .map((date) => {
                    const values = result.map((e) =>
                      e.timeline.find((t) => t.date === date),
                    );
                    return {
                      date,
                      A: values[0]
                        ? pct(
                            values[0].POS,
                            Number(values[0].POS) +
                              Number(values[0].NEG) +
                              Number(values[0].NEU),
                          )
                        : null,
                      B: values[1]
                        ? pct(
                            values[1].POS,
                            Number(values[1].POS) +
                              Number(values[1].NEG) +
                              Number(values[1].NEU),
                          )
                        : null,
                    };
                  })}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="date" tickFormatter={dateLabel} />
                <YAxis domain={[0, 100]} unit="%" />
                <Tooltip />
                <Legend />
                <Line dataKey="A" name={result[0].name} stroke={colors[0]} />
                <Line dataKey="B" name={result[1].name} stroke={colors[1]} />
              </LineChart>
            </ResponsiveContainer>
          </ChartCard>
          <div className="charts-grid">
            {result.map((e) => (
              <ChartCard key={e.name} title={`Bình luận gần nhất · ${e.name}`}>
                {e.comments.length ? (
                  e.comments.map((c) => (
                    <div className="compare-comment" key={c.comment_id}>
                      <small>{c.author || "Không rõ"}</small>
                      <p>{c.raw_text || c.cleaned_text}</p>
                      <button
                        className="detail-btn"
                        onClick={() => openCommentDetail(c.comment_id)}
                      >
                        Chi tiết AI
                      </button>
                    </div>
                  ))
                ) : (
                  <Empty />
                )}
              </ChartCard>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [videoUrl, setVideoUrl] = useState("");
  const [backfill, setBackfill] = useState(100);
  const [crawlMode, setCrawlMode] = useState("continue");
  const [crawler, setCrawler] = useState({ running: false, log_tail: "" });
  const [crawlerBusy, setCrawlerBusy] = useState(false);
  const [crawlerError, setCrawlerError] = useState("");
  const [pipelineNotice, setPipelineNotice] = useState(null);
  const lastCompletedRun = useRef("");
  const [selectedComment, setSelectedComment] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const [filters, setFilters] = useState(initialFilters);
  const [searchText, setSearchText] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const [refreshKey, setRefreshKey] = useState(0);
  const [options, setOptions] = useState({
    videos: [],
    entities: [],
    aspects: [],
  });
  const [data, setData] = useState({
    overview: initialOverview,
    sentiments: [],
    aspects: [],
    entities: [],
    trends: [],
    entitySentiments: [],
    aspectSentiments: [],
    timeline: [],
    videos: [],
    comments: { items: [], total: 0 },
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const limit = 20;
  const params = useMemo(() => {
    const p = new URLSearchParams();
    Object.entries({ ...filters, search }).forEach(([key, value]) => {
      if (value) p.set(key, value);
    });
    return p.toString();
  }, [filters, search]);
  const updateFilter = (key, value) => {
    setFilters((current) => ({
      ...current,
      [key]: value,
      ...(key === "entity_group" ? { entity: "" } : {}),
    }));
    setPage(0);
  };
  const resetFilters = () => {
    setFilters(initialFilters);
    setSearchText("");
    setSearch("");
    setPage(0);
  };
  const load = useCallback(
    async (signal) => {
      setLoading(true);
      setError("");
      try {
        const endpoints = {
          overview: "overview",
          sentiments: "sentiments",
          aspects: "aspects",
          entities: "entities",
          trends: "trends",
          entitySentiments: "entity-sentiments",
          aspectSentiments: "aspect-sentiments",
          timeline: "sentiment-timeline",
          videos: "video-comparison",
          comments: `comments-page`,
        };
        const pairs = await Promise.all(
          Object.entries(endpoints).map(async ([key, endpoint]) => {
            const query = new URLSearchParams(params);
            if (key === "comments") {
              query.set("limit", String(limit));
              query.set("offset", String(page * limit));
            }
            const response = await fetch(`${API}/${endpoint}?${query}`, {
              signal,
            });
            if (!response.ok)
              throw new Error(`${endpoint}: HTTP ${response.status}`);
            return [key, await response.json()];
          }),
        );
        if (!signal.aborted) {
          const result = Object.fromEntries(pairs);
          Object.keys(result).forEach((key) => {
            if (Array.isArray(result[key])) result[key] = numeric(result[key]);
          });
          setData(result);
        }
      } catch (err) {
        if (err.name !== "AbortError")
          setError(err.message || "Không thể tải dữ liệu");
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    },
    [params, page],
  );
  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load, refreshKey]);
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API}/options`, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error("Không tải được bộ lọc");
        return r.json();
      })
      .then(setOptions)
      .catch(() => {});
    return () => controller.abort();
  }, [refreshKey]);
  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const r = await fetch(`${API}/crawler/status`);
        if (r.ok && active) {
          const status = await r.json();
          if (!active) return;
          setCrawler(status);
          const run = status.run;
          if (
            run?.completed &&
            run.run_id &&
            run.run_id !== lastCompletedRun.current
          ) {
            lastCompletedRun.current = run.run_id;
            setPipelineNotice({
              type: "success",
              title: "Xử lý bình luận hoàn tất",
              message: `Đã lưu ${run.stored}/${run.downstream_target} bình luận vào PostgreSQL và Elasticsearch.`,
            });
            setRefreshKey((k) => k + 1);
          } else if (
            run?.finished &&
            run.has_warning &&
            run.run_id &&
            run.run_id !== lastCompletedRun.current
          ) {
            lastCompletedRun.current = run.run_id;
            setPipelineNotice({
              type: "warning",
              title: "Đã xử lý nhưng có bản ghi lỗi",
              message: `Crawler gửi ${run.crawler_sent}; AI xử lý ${run.spark_processed}; lưu thành công ${run.stored}. Có ${run.spark_failed + run.storage_failed} lỗi cần xem nhật ký.`,
            });
            setRefreshKey((k) => k + 1);
          }
        }
      } catch {
        /* Dashboard may still be starting */
      }
    };
    poll();
    const timer = setInterval(poll, 3000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);
  const crawlerAction = async (action) => {
    setCrawlerBusy(true);
    setCrawlerError("");
    try {
      const r = await fetch(`${API}/crawler/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body:
          action === "start"
            ? JSON.stringify({
                url: videoUrl,
                mode: crawlMode,
                backfill: Number(backfill),
                interval: 60,
              })
            : undefined,
      });
      const result = await r.json();
      if (!r.ok)
        throw new Error(
          typeof result.detail === "string"
            ? result.detail
            : `HTTP ${r.status}`,
        );
      setCrawler((prev) => ({ ...prev, ...result }));
    } catch (err) {
      setCrawlerError(err.message);
    } finally {
      setCrawlerBusy(false);
    }
  };
  const openCommentDetail = async (commentId) => {
    setSelectedComment(null);
    setDetailError("");
    setDetailLoading(true);
    try {
      const response = await fetch(
        `${API}/comments/${encodeURIComponent(commentId)}`,
      );
      const payload = await response.json();
      if (!response.ok)
        throw new Error(payload.detail || `HTTP ${response.status}`);
      setSelectedComment(payload);
    } catch (err) {
      setDetailError(err.message || "Không tải được chi tiết bình luận");
    } finally {
      setDetailLoading(false);
    }
  };

  const stopPipeline = async () => {
    setCrawlerBusy(true);
    setCrawlerError("");
    try {
      const r = await fetch(`${API}/pipeline/stop`, { method: "POST" });
      const result = await r.json();
      if (!r.ok) throw new Error(result.detail || `HTTP ${r.status}`);
      setCrawler((prev) => ({ ...prev, running: false }));
    } catch (err) {
      setCrawlerError(err.message);
    } finally {
      setCrawlerBusy(false);
    }
  };
  const {
    overview,
    sentiments,
    aspects,
    entities,
    trends,
    entitySentiments,
    aspectSentiments,
    timeline,
    videos,
    comments,
  } = data;
  const totalPages = Math.max(
    1,
    Math.ceil(Number(comments.total || 0) / limit),
  );
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <Activity size={25} />
          <span>GameShow ABSA</span>
        </div>
        <button
          className={`nav-item ${activeTab === "dashboard" ? "active" : ""}`}
          onClick={() => setActiveTab("dashboard")}
        >
          <Layers size={19} /> Dashboard
        </button>
        <button
          className={`nav-item ${activeTab === "compare" ? "active" : ""}`}
          onClick={() => setActiveTab("compare")}
        >
          <Users size={19} /> So sánh Entity
        </button>
        <div className="sidebar-bottom">
          Entity-Centric ABSA<small>Big Data Analytics Platform</small>
        </div>
      </aside>
      <main className="main-content">
        {activeTab === "compare" && (
          <EntityComparison
            options={options}
            refreshKey={refreshKey}
            openCommentDetail={openCommentDetail}
          />
        )}
        <div hidden={activeTab !== "dashboard"}>
          <header className="page-header">
            <div>
              <h1>Game Show Sentiment Dashboard</h1>
              <p className="subtitle">
                Phân tích bình luận YouTube bằng Spark và PhoBERT
              </p>
            </div>
            <button
              className="refresh-btn"
              onClick={() => setRefreshKey((k) => k + 1)}
              disabled={loading}
            >
              <RefreshCw size={17} />
              {loading ? "Đang tải..." : "Làm mới"}
            </button>
          </header>
          {error && (
            <div className="error-message">
              Không thể tải Dashboard API: {error}
            </div>
          )}
          <section className="crawler-card">
            <div className="crawler-title">
              <div>
                <h3>
                  <Link2 size={18} /> Thu thập bình luận từ YouTube
                </h3>
                <p>
                  Dán link video và nhấn Bắt đầu. Dashboard tự khởi động Storage
                  Consumer và Spark trước khi thu thập; AI Service (cổng 8001)
                  và Docker phải đang chạy.
                </p>
              </div>
              <span
                className={
                  crawler.running ? "crawler-state running" : "crawler-state"
                }
              >
                {crawler.running ? "Đang thu thập" : "Đang dừng"}
              </span>
            </div>
            <form
              className="crawler-form"
              onSubmit={(e) => {
                e.preventDefault();
                crawlerAction("start");
              }}
            >
              <label className="crawler-url">
                Link YouTube
                <input
                  required
                  type="url"
                  placeholder="https://www.youtube.com/watch?v=..."
                  value={videoUrl}
                  onChange={(e) => setVideoUrl(e.target.value)}
                  disabled={crawler.running}
                />
              </label>
              <label>
                Chế độ thu thập
                <select
                  value={crawlMode}
                  onChange={(e) => setCrawlMode(e.target.value)}
                  disabled={crawler.running}
                >
                  <option value="continue">
                    Crawl tiếp — chỉ lấy bình luận mới
                  </option>
                  <option value="restart">Crawl lại từ đầu</option>
                </select>
              </label>
              <label>
                Số bình luận ban đầu (chỉ áp dụng khi crawl lại)
                <input
                  type="number"
                  min="1"
                  max="10000"
                  value={backfill}
                  onChange={(e) => setBackfill(e.target.value)}
                  disabled={crawler.running || crawlMode === "continue"}
                />
              </label>
              <button type="submit" disabled={crawlerBusy || crawler.running}>
                <Play size={16} /> Bắt đầu
              </button>
              <button
                type="button"
                className="crawler-stop"
                disabled={crawlerBusy || !crawler.running}
                onClick={() => crawlerAction("stop")}
              >
                <Square size={16} /> Dừng thu thập
              </button>
              <button
                type="button"
                className="crawler-stop"
                disabled={
                  crawlerBusy ||
                  !(
                    crawler.pipeline?.spark?.running ||
                    crawler.pipeline?.storage?.running
                  )
                }
                onClick={stopPipeline}
              >
                Dừng toàn bộ pipeline
              </button>
            </form>
            {crawlerError && <p className="crawler-error">{crawlerError}</p>}
            {crawler.run && (
              <div className={`pipeline-progress ${crawler.run.phase}`}>
                <div className="pipeline-progress-head">
                  <strong>
                    {crawler.run.phase === "completed"
                      ? "Đã xử lý hoàn tất"
                      : crawler.run.phase === "warning"
                        ? "Pipeline cần kiểm tra"
                        : crawler.run.phase === "saving"
                          ? "Đang lưu kết quả"
                          : crawler.run.phase === "analyzing"
                            ? "Đang phân tích bằng AI"
                            : crawler.run.phase === "monitoring"
                              ? "Đang theo dõi bình luận mới"
                              : crawler.run.phase === "stopped"
                                ? "Đã dừng theo dõi"
                                : "Đang thu thập bình luận"}
                  </strong>
                  <span>
                    {crawler.run.mode === "continue"
                      ? `${fmt(crawler.run.stored)} bình luận mới đã lưu`
                      : `${fmt(crawler.run.stored)}/${fmt(crawler.run.downstream_target || crawler.run.target)} đã lưu`}
                  </span>
                </div>
                <div className="pipeline-progress-track">
                  <span
                    style={{
                      width: `${
                        crawler.run.mode === "continue"
                          ? crawler.run.crawler_sent
                            ? Math.min(
                                100,
                                Math.round(
                                  (crawler.run.stored /
                                    Math.max(1, crawler.run.crawler_sent)) *
                                    100,
                                ),
                              )
                            : 0
                          : Math.min(
                              100,
                              Math.round(
                                (crawler.run.stored /
                                  Math.max(
                                    1,
                                    crawler.run.downstream_target ||
                                      crawler.run.target,
                                  )) *
                                  100,
                              ),
                            )
                      }%`,
                    }}
                  />
                </div>
                <div className="pipeline-progress-stats">
                  <span>
                    {crawler.run.mode === "continue"
                      ? `Bình luận mới phát hiện: ${fmt(crawler.run.crawler_sent)}`
                      : `Thu thập: ${fmt(crawler.run.crawler_sent)}/${fmt(crawler.run.target)}`}
                  </span>
                  <span>AI: {fmt(crawler.run.spark_processed)}</span>
                  <span>Đã lưu: {fmt(crawler.run.stored)}</span>
                  {crawler.run.mode === "continue" &&
                    crawler.run.crawler_sent === 0 &&
                    crawler.running && (
                      <span>
                        Đang chờ bình luận mới; Crawler kiểm tra theo chu kỳ.
                      </span>
                    )}
                </div>
                {crawler.run.phase === "completed" && (
                  <p className="pipeline-success-text">
                    {crawler.run.mode === "continue"
                      ? "Đợt kiểm tra đã hoàn tất. Crawler tiếp tục theo dõi bình luận mới."
                      : "Tất cả bình luận gửi thành công đã được xử lý và lưu. Dashboard đã cập nhật số liệu."}
                  </p>
                )}
              </div>
            )}
            {pipelineNotice && (
              <div
                className={`pipeline-toast ${pipelineNotice.type}`}
                role="status"
                aria-live="polite"
              >
                <div>
                  <strong>{pipelineNotice.title}</strong>
                  <p>{pipelineNotice.message}</p>
                </div>
                <button
                  type="button"
                  onClick={() => setPipelineNotice(null)}
                  aria-label="Đóng thông báo"
                >
                  ×
                </button>
              </div>
            )}
            {crawler.video_id && (
              <p className="crawler-note">
                Video hiện tại: <strong>{crawler.video_id}</strong> · Pipeline
                tự động: Storage Consumer + Spark. Sau khi xử lý, nhấn “Làm mới”
                để cập nhật biểu đồ.
              </p>
            )}
            {crawler.pipeline && (
              <p className="crawler-note">
                Pipeline: Storage{" "}
                {crawler.pipeline.storage?.running ? "đang chạy" : "đã dừng"} ·
                Spark{" "}
                {crawler.pipeline.spark?.running ? "đang chạy" : "đã dừng"}
              </p>
            )}
            <details className="crawler-logs">
              <summary>Xem nhật ký thu thập</summary>
              <pre>{crawler.log_tail || "Chưa có nhật ký"}</pre>
            </details>
          </section>
          <section className="filter-card">
            <div className="filter-header">
              <h3>Bộ lọc phân tích</h3>
              <button className="clear-btn" onClick={resetFilters}>
                <FilterX size={16} /> Xóa bộ lọc
              </button>
            </div>
            <div className="filter-grid">
              <FilterSelect
                label="Video"
                value={filters.video_id}
                onChange={(v) => updateFilter("video_id", v)}
                options={options.videos}
              />
              <FilterSelect
                label="Nhóm thực thể"
                value={filters.entity_group}
                onChange={(v) => updateFilter("entity_group", v)}
                options={ENTITY_GROUPS}
              />
              <FilterSelect
                label={
                  filters.entity_group
                    ? "Thực thể (tên chuẩn)"
                    : "Thực thể (chọn nhóm trước)"
                }
                value={filters.entity}
                onChange={(v) => updateFilter("entity", v)}
                options={options.entities
                  .filter(
                    (e) =>
                      filters.entity_group &&
                      e.entity_type === filters.entity_group,
                  )
                  .map((e) => ({
                    value: e.value,
                    label: `${e.label} (${e.count ?? 0})${filters.entity_group ? "" : ` · ${e.entity_type}`}`,
                  }))
                  .filter(
                    (e, i, all) =>
                      all.findIndex((x) => x.value === e.value) === i,
                  )}
              />
              <FilterSelect
                label="Khía cạnh"
                value={filters.aspect}
                onChange={(v) => updateFilter("aspect", v)}
                options={options.aspects}
              />
              <FilterSelect
                label="Cảm xúc"
                value={filters.sentiment}
                onChange={(v) => updateFilter("sentiment", v)}
                options={[
                  { value: "POS", label: "Tích cực (POS)" },
                  { value: "NEG", label: "Tiêu cực (NEG)" },
                  { value: "NEU", label: "Trung lập (NEU)" },
                ]}
              />
              <label className="filter-field">
                <span>Từ ngày</span>
                <input
                  type="date"
                  value={filters.start_date}
                  max={filters.end_date || undefined}
                  onChange={(e) => updateFilter("start_date", e.target.value)}
                />
              </label>
              <label className="filter-field">
                <span>Đến ngày</span>
                <input
                  type="date"
                  value={filters.end_date}
                  min={filters.start_date || undefined}
                  onChange={(e) => updateFilter("end_date", e.target.value)}
                />
              </label>
            </div>
          </section>
          <div className="stats-grid">
            <StatCard
              title="Bình luận phù hợp"
              value={overview.total_comments}
              Icon={MessageSquare}
            />
            <StatCard
              title="ABSA Triplets"
              value={overview.total_aspects}
              Icon={Layers}
            />
            <StatCard
              title="Video"
              value={overview.total_videos}
              Icon={Video}
            />
            <StatCard
              title="Entities"
              value={overview.total_entities}
              Icon={Users}
            />
          </div>
          <div className="charts-grid">
            <ChartCard title="Phân bố cảm xúc" hint="Đếm theo ABSA triplets">
              {sentiments.length ? (
                <ResponsiveContainer width="100%" height={270}>
                  <PieChart>
                    <Pie
                      data={sentiments}
                      dataKey="count"
                      nameKey="sentiment"
                      cx="50%"
                      cy="50%"
                      outerRadius={90}
                      label
                    >
                      {sentiments.map((s, i) => (
                        <Cell
                          key={i}
                          fill={SENTIMENT_COLORS[s.sentiment] || "#5b45d6"}
                        />
                      ))}
                    </Pie>
                    <Tooltip />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <Empty />
              )}
            </ChartCard>
            <ChartCard
              title="Cảm xúc theo thực thể đã chuẩn hóa"
              hint="POS / NEG / NEU"
            >
              <SentimentBars data={entitySentiments} />
            </ChartCard>
            <ChartCard
              title="Cảm xúc theo khía cạnh"
              hint="VOCAL, DANCE, PERFORMANCE..."
            >
              <SentimentBars data={aspectSentiments} />
            </ChartCard>
            <ChartCard
              title="So sánh cảm xúc theo video"
              hint="Số lượt đánh giá ABSA"
            >
              <SentimentBars data={videos} dataKey="video_id" />
            </ChartCard>
            <ChartCard
              title="Xu hướng cảm xúc theo thời gian"
              hint="Theo ngày đăng bình luận"
            >
              {timeline.length ? (
                <ResponsiveContainer width="100%" height={280}>
                  <LineChart data={timeline}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="date"
                      tickFormatter={dateLabel}
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis allowDecimals={false} />
                    <Tooltip labelFormatter={dateLabel} />
                    <Legend />
                    {["POS", "NEG", "NEU"].map((s) => (
                      <Line
                        key={s}
                        type="monotone"
                        dataKey={s}
                        stroke={SENTIMENT_COLORS[s]}
                        strokeWidth={2}
                        dot={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <Empty />
              )}
            </ChartCard>
            <ChartCard
              title="Số bình luận theo thời gian"
              hint="Đếm bình luận duy nhất"
            >
              {trends.length ? (
                <ResponsiveContainer width="100%" height={280}>
                  <LineChart data={trends}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="date"
                      tickFormatter={dateLabel}
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis allowDecimals={false} />
                    <Tooltip labelFormatter={dateLabel} />
                    <Line
                      type="monotone"
                      dataKey="count"
                      stroke="#5b45d6"
                      strokeWidth={3}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <Empty />
              )}
            </ChartCard>
          </div>
          <section className="comments-card">
            <div className="table-header">
              <div>
                <h3>Khám phá bình luận YouTube</h3>
                <p className="table-subtitle">
                  {fmt(comments.total)} bình luận phù hợp ·{" "}
                  {comments.search_backend === "elasticsearch"
                    ? "Elasticsearch Full-text Search"
                    : "PostgreSQL Analytics"}
                </p>
              </div>
              <form
                className="search-box"
                onSubmit={(e) => {
                  e.preventDefault();
                  setPage(0);
                  setSearch(searchText.trim());
                }}
              >
                <Search size={17} />
                <input
                  placeholder="Từ khóa, tác giả, video ID..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                />
                <button type="submit">Tìm</button>
              </form>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Comment ID</th>
                    <th>Tác giả</th>
                    <th>Nội dung</th>
                    <th>Video</th>
                    <th>Ngày đăng</th>
                    <th>Phân tích AI</th>
                  </tr>
                </thead>
                <tbody>
                  {comments.items.map((comment) => (
                    <tr key={comment.comment_id}>
                      <td className="id-cell" title={comment.comment_id}>
                        {comment.comment_id}
                      </td>
                      <td>{comment.author || "Không rõ"}</td>
                      <td className="comment-text">
                        {comment.raw_text || comment.cleaned_text}
                      </td>
                      <td className="id-cell">{comment.video_id}</td>
                      <td>
                        {comment.published_at
                          ? new Date(comment.published_at).toLocaleDateString(
                              "vi-VN",
                            )
                          : "—"}
                      </td>
                      <td>
                        <div className="ai-summary">
                          {(comment.entities_json || []).length} entities ·{" "}
                          {(comment.opinions_json || []).length} opinions
                        </div>
                        <button
                          className="detail-btn"
                          onClick={() => openCommentDetail(comment.comment_id)}
                        >
                          <Eye size={14} /> Chi tiết AI
                        </button>
                      </td>
                    </tr>
                  ))}
                  {!comments.items.length && (
                    <tr>
                      <td colSpan="6" className="empty">
                        Không có bình luận phù hợp
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            <div className="pagination">
              <span>
                Trang {page + 1}/{totalPages} · {fmt(comments.total)} bình luận
              </span>
              <div>
                <button
                  disabled={page === 0 || loading}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  <ChevronLeft size={16} /> Trước
                </button>
                <button
                  disabled={page + 1 >= totalPages || loading}
                  onClick={() => setPage((p) => p + 1)}
                >
                  Sau <ChevronRight size={16} />
                </button>
              </div>
            </div>
          </section>
        </div>
        {(detailLoading || detailError || selectedComment) && (
          <div
            className="modal-backdrop"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) {
                setSelectedComment(null);
                setDetailError("");
              }
            }}
          >
            <section
              className="detail-modal"
              role="dialog"
              aria-modal="true"
              aria-label="Chi tiết phân tích AI"
            >
              <header className="detail-modal-header">
                <div>
                  <h2>Chi tiết phân tích bình luận</h2>
                </div>
                <button
                  className="modal-close"
                  onClick={() => {
                    setSelectedComment(null);
                    setDetailError("");
                  }}
                  aria-label="Đóng"
                >
                  <X size={20} />
                </button>
              </header>
              {detailLoading && <p className="empty">Đang tải kết quả AI...</p>}
              {detailError && (
                <div className="error-message">{detailError}</div>
              )}
              {selectedComment && (
                <div className="detail-content">
                  <div className="detail-comment">
                    <small>BÌNH LUẬN GỐC</small>
                    <p>
                      {selectedComment.raw_text ||
                        selectedComment.cleaned_text ||
                        "Không có nội dung"}
                    </p>
                    <small>
                      Video: {selectedComment.video_id} · Tác giả:{" "}
                      {selectedComment.author || "Không rõ"}
                    </small>
                  </div>
                  <div className="detail-section">
                    <h3>1. Entity Extraction</h3>
                    {(selectedComment.entities_json || []).length ? (
                      <div className="detail-chip-list">
                        {selectedComment.entities_json.map((entity, i) => (
                          <span
                            className="detail-chip"
                            key={`${entity.entity}-${i}`}
                          >
                            <strong>{entity.entity}</strong>
                            <small>{entity.entity_type || "ENTITY"}</small>
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="detail-empty">
                        Không phát hiện Entity trong bình luận này.
                      </p>
                    )}
                  </div>
                  <div className="detail-section">
                    <h3>2. Opinion Extraction</h3>
                    {(selectedComment.opinions_json || []).length ? (
                      <div className="detail-table-wrap">
                        <table className="detail-table">
                          <thead>
                            <tr>
                              <th>Opinion span</th>
                              <th>Vị trí</th>
                              <th>Aspect</th>
                              <th>Sentiment</th>
                              <th>Confidence</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedComment.opinions_json.map((op, i) => (
                              <tr key={`${op.start}-${op.end}-${i}`}>
                                <td>{op.text}</td>
                                <td>
                                  {op.start}–{op.end}
                                </td>
                                <td>{op.aspect || "—"}</td>
                                <td>
                                  <span
                                    className={`sentiment-pill ${String(op.sentiment || "").toLowerCase()}`}
                                  >
                                    {op.sentiment || "—"}
                                  </span>
                                </td>
                                <td>
                                  {op.sentiment_confidence != null
                                    ? `${(Number(op.sentiment_confidence) * 100).toFixed(2)}%`
                                    : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <p className="detail-empty">Không phát hiện Opinion.</p>
                    )}
                  </div>
                  <div className="detail-section">
                    <h3>3. Entity–Opinion Relations / ABSA Triplets</h3>
                    {(selectedComment.absa_triplets || []).length ? (
                      <div className="detail-table-wrap">
                        <table className="detail-table">
                          <thead>
                            <tr>
                              <th>Entity</th>
                              <th>Aspect</th>
                              <th>Opinion</th>
                              <th>Sentiment</th>
                              <th>Aspect conf.</th>
                              <th>Sentiment conf.</th>
                              <th>Relation conf.</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedComment.absa_triplets.map((triplet, i) => (
                              <tr
                                key={`${triplet.entity}-${triplet.opinion_start}-${i}`}
                              >
                                <td>
                                  <strong>{triplet.entity}</strong>
                                  <small className="cell-sub">
                                    {triplet.entity_type}
                                  </small>
                                </td>
                                <td>{triplet.aspect}</td>
                                <td>{triplet.opinion_span}</td>
                                <td>
                                  <span
                                    className={`sentiment-pill ${String(triplet.sentiment || "").toLowerCase()}`}
                                  >
                                    {triplet.sentiment}
                                  </span>
                                </td>
                                <td>
                                  {triplet.aspect_confidence != null
                                    ? `${(Number(triplet.aspect_confidence) * 100).toFixed(2)}%`
                                    : "—"}
                                </td>
                                <td>
                                  {triplet.sentiment_confidence != null
                                    ? `${(Number(triplet.sentiment_confidence) * 100).toFixed(2)}%`
                                    : "—"}
                                </td>
                                <td>
                                  {triplet.relation_confidence != null
                                    ? `${(Number(triplet.relation_confidence) * 100).toFixed(2)}%`
                                    : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <p className="detail-empty">
                        Không có ABSA Triplet được liên kết. Bình luận có thể
                        chứa Opinion nhưng không xác định được Entity/Relation.
                      </p>
                    )}
                  </div>
                  <details className="raw-json">
                    <summary>
                      <ChevronDown size={15} /> Xem JSON AI gốc
                    </summary>
                    <pre>
                      {JSON.stringify(
                        {
                          entities: selectedComment.entities_json,
                          opinions: selectedComment.opinions_json,
                          relations: selectedComment.relations_json,
                          absa_triplets: selectedComment.absa_triplets,
                        },
                        null,
                        2,
                      )}
                    </pre>
                  </details>
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
export default App;
