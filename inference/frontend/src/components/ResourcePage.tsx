import {
  ResponsiveContainer, AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip,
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

type ChartDef = {
  title: string
  dataKey: keyof TimelinePoint
  color: string
  fill: string
  unit?: string
}

const charts: ChartDef[] = [
  { title: 'CPU USAGE (%)', dataKey: 'cpu_pct', color: '#f59e0b', fill: 'rgba(245, 158, 11, 0.15)', unit: '%' },
  { title: 'MEMORY RSS (MB)', dataKey: 'rss_mb', color: '#8b5cf6', fill: 'rgba(139, 92, 246, 0.15)', unit: ' MB' },
  { title: 'EVENT RATE (events/sec)', dataKey: 'rate', color: '#3b82f6', fill: 'rgba(59, 130, 246, 0.15)', unit: '/s' },
  { title: 'WRITE RATE (KB/s)', dataKey: 'write_kbps', color: '#ef4444', fill: 'rgba(239, 68, 68, 0.15)', unit: ' KB/s' },
  { title: 'ACTIVE MONITORED PIDs', dataKey: 'pids', color: '#22c55e', fill: 'rgba(34, 197, 94, 0.15)' },
  { title: 'BUFFER DROPPED', dataKey: 'lost', color: '#6b7280', fill: 'rgba(107, 114, 128, 0.15)' },
]

export function ResourcePage({ data, timeline }: Props) {
  const r = data.resources

  const stats = [
    { label: 'CPU', value: `${r.cpu_pct}%`, warn: r.cpu_pct > 50 },
    { label: 'Memory', value: `${r.rss_mb} MB`, warn: r.rss_mb > 500 },
    { label: 'Uptime', value: data.uptime, warn: false },
    { label: 'Total Events', value: data.total_events.toLocaleString(), warn: false },
    { label: 'Buffer Dropped', value: data.lost_events.toLocaleString(), warn: data.lost_events > 0 },
    { label: 'CPU Cores', value: r.cpu_cores.toString(), warn: false },
  ]

  return (
    <div style={{ padding: '16px 24px' }}>
      {/* Stat cards */}
      <div style={{ display: 'flex', gap: '12px', marginBottom: '20px', flexWrap: 'wrap' }}>
        {stats.map((s) => (
          <div key={s.label} style={{
            padding: '10px 20px', borderRadius: '6px',
            backgroundColor: s.warn ? 'rgba(239, 68, 68, 0.1)' : 'rgba(59, 130, 246, 0.08)',
            border: `1px solid ${s.warn ? '#7f1d1d' : '#1e3a5f'}`,
            minWidth: '120px',
          }}>
            <div style={{ fontSize: '11px', color: '#888' }}>{s.label}</div>
            <div style={{
              fontSize: '20px', fontWeight: 700,
              color: s.warn ? '#ef4444' : '#e5e5e5',
            }}>
              {s.value}
            </div>
          </div>
        ))}
      </div>

      {/* Charts grid — 2 columns */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(450px, 1fr))',
        gap: '20px',
      }}>
        {charts.map((chart) => (
          <div key={chart.dataKey} style={{
            backgroundColor: 'rgba(255,255,255,0.02)',
            border: '1px solid #222',
            borderRadius: '8px',
            padding: '12px 16px',
          }}>
            <div style={{ color: '#888', fontSize: '11px', marginBottom: '8px', letterSpacing: '0.5px' }}>
              {chart.title}
            </div>
            {timeline.length > 2 ? (
              <ResponsiveContainer width="100%" height={160}>
                <AreaChart data={timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                  <XAxis dataKey="t" tickFormatter={formatTime} stroke="#666" fontSize={10} />
                  <YAxis stroke="#666" fontSize={10} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                    labelFormatter={(v) => `Uptime: ${formatTime(v as number)}`}
                    formatter={(v: number) => [`${v}${chart.unit ?? ''}`, chart.title]}
                  />
                  <Area
                    type="monotone"
                    dataKey={chart.dataKey}
                    name={chart.title}
                    fill={chart.fill}
                    stroke={chart.color}
                    strokeWidth={1.5}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div style={{ height: 160, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#555' }}>
                Collecting data...
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
