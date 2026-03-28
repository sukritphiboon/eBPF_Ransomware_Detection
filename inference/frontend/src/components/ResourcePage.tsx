import { useState } from 'react'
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
  { title: 'WRITE RATE (MB/s)', dataKey: 'write_mbps', color: '#ef4444', fill: 'rgba(239, 68, 68, 0.15)', unit: ' MB/s' },
  { title: 'ACTIVE MONITORED PIDs', dataKey: 'pids', color: '#22c55e', fill: 'rgba(34, 197, 94, 0.15)' },
  { title: 'BUFFER DROPPED', dataKey: 'lost', color: '#6b7280', fill: 'rgba(107, 114, 128, 0.15)' },
]

export function ResourcePage({ data, timeline }: Props) {
  const r = data.resources

  const stats = [
    { label: 'CPU', value: `${r.cpu_pct}%`, warn: r.cpu_pct > 50 },
    { label: 'Memory', value: `${r.rss_mb} MB`, warn: r.rss_mb > 800 },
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

      {/* Snapshot Toggle */}
      <div style={{
        marginTop: '20px',
        backgroundColor: 'rgba(255,255,255,0.02)',
        border: '1px solid #222',
        borderRadius: '8px',
        padding: '12px 16px',
        display: 'flex', justifyContent: 'space-between', alignItems: 'center',
      }}>
        <div>
          <div style={{ color: '#888', fontSize: '11px', letterSpacing: '0.5px' }}>
            AUTO SNAPSHOT ON ALERT
          </div>
          <div style={{ fontSize: '11px', color: '#555', marginTop: '4px' }}>
            {data.snapshot_enabled
              ? 'Filesystem snapshot will be created before quarantine (Timeshift/btrfs/LVM)'
              : 'Snapshot disabled — only SIGSTOP quarantine on alert'}
          </div>
        </div>
        <button
          onClick={async () => {
            await fetch('/api/snapshot/toggle', { method: 'POST' })
          }}
          style={{
            padding: '8px 20px',
            borderRadius: '6px',
            border: 'none',
            cursor: 'pointer',
            fontSize: '13px',
            fontWeight: 600,
            fontFamily: 'inherit',
            backgroundColor: data.snapshot_enabled ? 'rgba(34, 197, 94, 0.2)' : 'rgba(107, 114, 128, 0.2)',
            color: data.snapshot_enabled ? '#22c55e' : '#999',
          }}
        >
          {data.snapshot_enabled ? 'ON' : 'OFF'}
        </button>
      </div>

      {/* Filtered Processes */}
      <div style={{
        marginTop: '20px',
        backgroundColor: 'rgba(255,255,255,0.02)',
        border: '1px solid #222',
        borderRadius: '8px',
        padding: '12px 16px',
      }}>
        <div style={{ color: '#888', fontSize: '11px', marginBottom: '12px', letterSpacing: '0.5px' }}>
          FILTERED EVENTS (not monitored by model)
        </div>

        {/* BPF-level filter stats */}
        <div style={{ display: 'flex', gap: '16px', marginBottom: '12px', flexWrap: 'wrap' }}>
          <div style={{ padding: '8px 16px', borderRadius: '4px', backgroundColor: 'rgba(107,114,128,0.1)', border: '1px solid #333' }}>
            <div style={{ fontSize: '10px', color: '#888' }}>Total Hooked (eBPF)</div>
            <div style={{ fontSize: '18px', fontWeight: 700, color: '#e5e5e5' }}>{data.total_hooked.toLocaleString()}</div>
          </div>
          <div style={{ padding: '8px 16px', borderRadius: '4px', backgroundColor: 'rgba(107,114,128,0.1)', border: '1px solid #333' }}>
            <div style={{ fontSize: '10px', color: '#888' }}>Passed to Model</div>
            <div style={{ fontSize: '18px', fontWeight: 700, color: '#22c55e' }}>{data.total_events.toLocaleString()}</div>
          </div>
          <div style={{ padding: '8px 16px', borderRadius: '4px', backgroundColor: 'rgba(107,114,128,0.1)', border: '1px solid #333' }}>
            <div style={{ fontSize: '10px', color: '#888' }}>Filtered (BPF + Python)</div>
            <div style={{ fontSize: '18px', fontWeight: 700, color: '#f59e0b' }}>
              {((data as Record<string, unknown>).filtered_total as number ?? (data.total_hooked - data.total_events)).toLocaleString()}
            </div>
          </div>
          <div style={{ padding: '8px 16px', borderRadius: '4px', backgroundColor: 'rgba(107,114,128,0.1)', border: '1px solid #333' }}>
            <div style={{ fontSize: '10px', color: '#888' }}>Filter Rate</div>
            <div style={{ fontSize: '18px', fontWeight: 700, color: '#6b7280' }}>
              {data.total_hooked > 0
                ? ((1 - data.total_events / data.total_hooked) * 100).toFixed(1)
                : '0'}%
            </div>
          </div>
        </div>

        {/* BPF-level blacklist */}
        <div style={{ marginBottom: '8px' }}>
          <div style={{ fontSize: '10px', color: '#888', marginBottom: '4px' }}>BPF KERNEL-LEVEL FILTER (skipped before ring buffer)</div>
          <div style={{ fontSize: '11px', color: '#666', lineHeight: 1.6 }}>
            gnome-shell, Xorg, VBox*, gdbus, ibus-*, gmain, gvfs-*, KMS thread, systemd-*, upowerd
          </div>
        </div>

        {/* Buffer Dropped by PID */}
        {data.drop_by_pid && data.drop_by_pid.length > 0 && (
          <div style={{ marginTop: '12px' }}>
            <div style={{ fontSize: '10px', color: '#ef4444', marginBottom: '4px' }}>
              BUFFER DROPPED BY PROCESS (ring buffer overflow)
            </div>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
              <thead>
                <tr>
                  <th style={{ textAlign: 'left', padding: '4px 12px', borderBottom: '1px solid #333', color: '#888' }}>PID</th>
                  <th style={{ textAlign: 'left', padding: '4px 12px', borderBottom: '1px solid #333', color: '#888' }}>Process</th>
                  <th style={{ textAlign: 'right', padding: '4px 12px', borderBottom: '1px solid #333', color: '#888' }}>Dropped</th>
                </tr>
              </thead>
              <tbody>
                {data.drop_by_pid.map((dp) => (
                  <tr key={dp.pid}>
                    <td style={{ padding: '3px 12px', color: '#999', fontVariantNumeric: 'tabular-nums' }}>{dp.pid}</td>
                    <td style={{ padding: '3px 12px', color: '#ef4444' }}>{dp.comm}</td>
                    <td style={{ padding: '3px 12px', textAlign: 'right', color: '#ef4444', fontVariantNumeric: 'tabular-nums' }}>
                      {dp.drops.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Python-level filtered processes */}
        {data.filtered_processes && data.filtered_processes.length > 0 && (
          <div style={{ marginTop: '12px' }}>
            <div style={{ fontSize: '10px', color: '#888', marginBottom: '4px' }}>PYTHON-LEVEL FILTER (blacklist + whitelist)</div>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
              <thead>
                <tr>
                  <th style={{ textAlign: 'left', padding: '4px 12px', borderBottom: '1px solid #333', color: '#888' }}>Process</th>
                  <th style={{ textAlign: 'right', padding: '4px 12px', borderBottom: '1px solid #333', color: '#888' }}>Events</th>
                </tr>
              </thead>
              <tbody>
                {data.filtered_processes.map((fp) => (
                  <tr key={fp.comm}>
                    <td style={{ padding: '3px 12px', color: '#999' }}>{fp.comm}</td>
                    <td style={{ padding: '3px 12px', textAlign: 'right', color: '#666', fontVariantNumeric: 'tabular-nums' }}>
                      {fp.events.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
