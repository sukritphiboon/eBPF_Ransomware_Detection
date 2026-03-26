import {
  ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, ReferenceLine,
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

        {/* Max Probability Chart — clickable */}
        <div style={{ flex: '1 1 45%', minWidth: '400px' }}>
          <div style={{ color: '#777', fontSize: '11px', marginBottom: '4px' }}>
            MAX PROBABILITY (click point for details)
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <ComposedChart
              data={data}
              onClick={(e) => {
                if (e?.activePayload?.[0]?.payload) {
                  const point = e.activePayload[0].payload as TimelinePoint
                  if (point.top_pid && onPointClick) {
                    onPointClick(point.top_pid)
                  }
                }
              }}
              style={{ cursor: 'pointer' }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis
                dataKey="t" tickFormatter={formatTime}
                stroke="#666" fontSize={10}
              />
              <YAxis domain={[0, 1]} stroke="#666" fontSize={10} />
              <Tooltip
                contentStyle={{ backgroundColor: '#1a1a1a', border: '1px solid #333', fontSize: '12px' }}
                labelFormatter={(v) => `Uptime: ${formatTime(v as number)}`}
                formatter={(value: number, _name: string, props: { payload: TimelinePoint }) => {
                  const p = props.payload
                  return [
                    `${value.toFixed(4)} (PID=${p.top_pid ?? '-'} ${p.top_comm ?? ''})`,
                    'Max Prob',
                  ]
                }}
              />
              <ReferenceLine
                y={threshold} stroke="#ef4444" strokeDasharray="6 3"
                label={{ value: `Threshold ${threshold}`, fill: '#ef4444', fontSize: 10, position: 'right' }}
              />
              <defs>
                <linearGradient id="probGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#ef4444" stopOpacity={0.3} />
                  <stop offset={`${(1 - threshold) * 100}%`} stopColor="#ef4444" stopOpacity={0.1} />
                  <stop offset={`${(1 - threshold) * 100}%`} stopColor="#22c55e" stopOpacity={0.1} />
                  <stop offset="100%" stopColor="#22c55e" stopOpacity={0.05} />
                </linearGradient>
              </defs>
              <Area
                type="monotone" dataKey="max_prob" name="Max Prob"
                fill="url(#probGrad)" stroke="#f59e0b" strokeWidth={2}
                dot={false} activeDot={{ r: 5, fill: '#f59e0b', cursor: 'pointer' }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
