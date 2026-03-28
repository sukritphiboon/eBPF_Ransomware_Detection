import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip,
} from 'recharts'
import type { DashboardSnapshot, TimelinePoint } from '../types'

type Props = {
  data: DashboardSnapshot
  timeline: TimelinePoint[]
}

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

export function ResourceMonitor({ data, timeline }: Props) {
  const r = data.resources

  const stats = [
    { label: 'Memory (RSS)', value: `${r.rss_mb} MB`, warn: r.rss_mb > 500 },
    { label: 'CPU Total', value: `${r.cpu_total}s`, warn: false },
    { label: 'CPU Avg', value: `${r.cpu_pct}%`, warn: r.cpu_pct > 50 },
    { label: 'Buffer Dropped', value: data.lost_events.toLocaleString(), warn: data.lost_events > 0,
      tooltip: 'Events dropped when ring buffer is full. Near-zero under normal load.' },
  ]

  return (
    <div style={{ padding: '16px 24px' }}>
      <h2 style={{ fontSize: '14px', color: '#999', marginBottom: '12px' }}>
        TRACE Resource Usage
      </h2>

      {/* Stats */}
      <div style={{ display: 'flex', gap: '16px', marginBottom: '12px', flexWrap: 'wrap' }}>
        {stats.map((s) => (
          <div key={s.label} title={'tooltip' in s ? (s as {tooltip: string}).tooltip : ''} style={{
            padding: '8px 16px', borderRadius: '4px',
            backgroundColor: s.warn ? 'rgba(239, 68, 68, 0.1)' : 'rgba(59, 130, 246, 0.1)',
            border: `1px solid ${s.warn ? '#7f1d1d' : '#1e3a5f'}`,
          }}>
            <div style={{ fontSize: '11px', color: '#999' }}>{s.label}</div>
            <div style={{
              fontSize: '18px', fontWeight: 700,
              color: s.warn ? '#ef4444' : '#e5e5e5',
            }}>
              {s.value}
            </div>
          </div>
        ))}
      </div>

      {/* Memory timeline chart */}
      {timeline.length > 2 && (
        <div>
          <div style={{ color: '#777', fontSize: '11px', marginBottom: '4px' }}>
            MEMORY USAGE OVER TIME (MB)
          </div>
          <ResponsiveContainer width="100%" height={120}>
            <AreaChart data={timeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis dataKey="t" tickFormatter={formatTime} stroke="#666" fontSize={10} />
              <YAxis stroke="#666" fontSize={10} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                labelFormatter={(v) => `Uptime: ${formatTime(v as number)}`}
                formatter={(v: number) => [`${v} MB`, 'RSS']}
              />
              <Area
                type="monotone" dataKey="rss_mb" name="RSS"
                fill="rgba(139, 92, 246, 0.15)" stroke="#8b5cf6" strokeWidth={1.5}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  )
}
