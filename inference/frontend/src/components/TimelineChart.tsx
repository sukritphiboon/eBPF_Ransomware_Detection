import {
  ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis,
  CartesianGrid, Tooltip,
} from 'recharts'
import type { TimelinePoint } from '../types'

type Props = {
  data: TimelinePoint[]
  threshold: number
  onPointClick?: (pid: number | null) => void
}

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60)
  const s = Math.floor(sec % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

export function TimelineChart({ data, threshold, onPointClick }: Props) {
  if (data.length < 2) {
    return (
      <div style={{ padding: '16px 24px', color: '#666', fontSize: '13px' }}>
        Collecting timeline data...
      </div>
    )
  }

  return (
    <div style={{ padding: '16px 24px' }}>
      <h2 style={{ fontSize: '14px', color: '#999', marginBottom: '12px' }}>
        Timeline (last 2 minutes)
      </h2>

      <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
        {/* Event Rate Chart */}
        <div style={{ flex: '1 1 45%', minWidth: '400px' }}>
          <div style={{ color: '#777', fontSize: '11px', marginBottom: '4px' }}>
            EVENT RATE (events/sec)
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <ComposedChart data={data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis
                dataKey="t" tickFormatter={formatTime}
                stroke="#666" fontSize={10}
              />
              <YAxis stroke="#666" fontSize={10} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                labelFormatter={(v) => `Uptime: ${formatTime(v as number)}`}
              />
              <Area
                type="monotone" dataKey="rate" name="Rate"
                fill="rgba(59, 130, 246, 0.15)" stroke="#3b82f6" strokeWidth={1.5}
              />
              <Line
                type="monotone" dataKey="pids" name="Active PIDs"
                stroke="#8b5cf6" strokeWidth={1} dot={false}
                yAxisId="right"
              />
              <YAxis yAxisId="right" orientation="right" stroke="#8b5cf6" fontSize={10} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        {/* I/O Rate Chart (Read + Write) */}
        <div style={{ flex: '1 1 45%', minWidth: '400px' }}>
          <div style={{ color: '#777', fontSize: '11px', marginBottom: '4px' }}>
            I/O RATE (MB/s) — <span style={{ color: '#ef4444' }}>Write</span> / <span style={{ color: '#3b82f6' }}>Read</span>
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <ComposedChart data={data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis
                dataKey="t" tickFormatter={formatTime}
                stroke="#666" fontSize={10}
              />
              <YAxis stroke="#666" fontSize={10} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                labelFormatter={(v) => `Uptime: ${formatTime(v as number)}`}
                content={({ active, payload, label }) => {
                  if (!active || !payload?.length) return null
                  const p = payload[0]?.payload as TimelinePoint
                  return (
                    <div style={{ backgroundColor: '#1a1a1a', border: '1px solid #333', padding: '8px 12px', fontSize: '12px' }}>
                      <div style={{ color: '#999', marginBottom: '4px' }}>Uptime: {formatTime(label as number)}</div>
                      <div style={{ color: '#ef4444' }}>
                        Write: {p.write_mbps ?? 0} MB/s
                        {p.top_writer_pid ? ` (PID=${p.top_writer_pid} ${p.top_writer_comm ?? ''})` : ''}
                      </div>
                      <div style={{ color: '#3b82f6' }}>
                        Read: {p.read_mbps ?? 0} MB/s
                        {p.top_reader_pid ? ` (PID=${p.top_reader_pid} ${p.top_reader_comm ?? ''})` : ''}
                      </div>
                    </div>
                  )
                }}
              />
              <Area
                type="basis" dataKey="write_mbps" name="Write MB/s"
                fill="rgba(239, 68, 68, 0.15)" stroke="#ef4444" strokeWidth={1.5}
              />
              <Area
                type="basis" dataKey="read_mbps" name="Read MB/s"
                fill="rgba(59, 130, 246, 0.10)" stroke="#3b82f6" strokeWidth={1.5}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
