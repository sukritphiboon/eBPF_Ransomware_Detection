import type { DashboardSnapshot } from '../types'

type Props = {
  data: DashboardSnapshot
}

function formatNumber(n: number): string {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M'
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K'
  return n.toString()
}

export function StatsBar({ data }: Props) {
  const lostPct = data.total_events > 0
    ? ((data.lost_events / (data.total_events + data.lost_events)) * 100).toFixed(0)
    : '0'

  const stats = [
    { label: 'Events Processed', value: formatNumber(data.total_events) },
    { label: 'Rate', value: `${formatNumber(data.rate)}/s` },
    { label: 'PIDs', value: data.active_pids.toString() },
    { label: 'Alerts', value: data.alert_count.toString(), warn: data.alert_count > 0 },
    { label: 'Uptime', value: data.uptime },
    { label: 'Buffer Overflow', value: `${formatNumber(data.lost_events)} (${lostPct}%)`, warn: false,
      tooltip: 'System noise events dropped from perf buffer. Does not affect ransomware detection.' },
  ]

  return (
    <div style={{
      display: 'flex', gap: '24px', padding: '12px 24px',
      borderBottom: '1px solid #333', flexWrap: 'wrap',
    }}>
      {stats.map((s) => (
        <div key={s.label} style={{ display: 'flex', gap: '6px', alignItems: 'baseline' }}
             title={'tooltip' in s ? (s as {tooltip: string}).tooltip : ''}>
          <span style={{ color: '#999', fontSize: '12px' }}>{s.label}</span>
          <span style={{
            fontSize: '16px', fontWeight: 600,
            color: s.warn ? '#ef4444' : '#e5e5e5',
          }}>
            {s.value}
          </span>
        </div>
      ))}
    </div>
  )
}
