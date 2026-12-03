import { useState } from 'react'
import { useWebSocket } from './hooks/useWebSocket'
import { Header } from './components/Header'
import { StatsBar } from './components/StatsBar'
import { ProcessTable } from './components/ProcessTable'
import { AlertHistory } from './components/AlertHistory'
import { TimelineChart } from './components/TimelineChart'
import { ProcessDetail } from './components/ProcessDetail'
import { ResourcePage } from './components/ResourcePage'
import type { ProcessInfo, AlertRecord } from './types'
// ResourceMonitor removed — replaced by ResourcePage with tabs

const THRESHOLD = 0.85
type Tab = 'detection' | 'resources'

function App() {
  const { data, status } = useWebSocket()
  const [selectedProcess, setSelectedProcess] = useState<ProcessInfo | null>(null)
  const [activeTab, setActiveTab] = useState<Tab>('detection')

  function handleTimelineClick(pid: number | null) {
    if (!pid || !data) return
    const proc = data.processes.find(p => p.pid === pid)
    if (proc) setSelectedProcess(proc)
  }

  function handleProcessClick(proc: ProcessInfo) {
    setSelectedProcess(proc)
  }

  function handleAlertDetail(alert: AlertRecord) {
    if (!data) return
    const proc = data.processes.find(p => p.pid === alert.pid)
    if (proc) {
      setSelectedProcess(proc)
    } else {
      // Process exited or quarantined — reconstruct from alert record
      setSelectedProcess({
        pid: alert.pid,
        ppid: alert.ppid ?? 0,
        comm: alert.comm,
        prob: alert.prob,
        events: alert.events_processed,
        chunks: alert.chunks_processed ?? 0,
        write_mb: alert.write_bytes / (1024 * 1024),
        elapsed: alert.elapsed_sec,
        alerted: true,
        read_count: alert.read_count ?? 0,
        write_count: alert.write_count ?? 0,
        rename_count: alert.rename_count ?? 0,
      })
    }
  }

  return (
    <div style={{
      minHeight: '100vh', backgroundColor: '#111', color: '#e5e5e5',
      fontFamily: "'JetBrains Mono', 'Fira Code', 'Consolas', monospace",
    }}>
      <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.4; }
        }
        * { box-sizing: border-box; }
        table { font-variant-numeric: tabular-nums; }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-thumb { background: #444; border-radius: 3px; }
      `}</style>

      <Header status={status} hasAlert={data?.has_active_alert ?? false} />

      {status === 'disconnected' && (
        <div style={{
          padding: '8px 24px', backgroundColor: 'rgba(234, 179, 8, 0.1)',
          borderBottom: '1px solid #713f12', color: '#f59e0b', fontSize: '12px',
        }}>
          WebSocket disconnected — reconnecting automatically...
        </div>
      )}

      {/* Tab Navigation */}
      <div style={{
        display: 'flex', gap: '0', borderBottom: '1px solid #333',
      }}>
        {([['detection', 'Detection'], ['resources', 'Resources']] as [Tab, string][]).map(([tab, label]) => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            style={{
              padding: '10px 24px',
              backgroundColor: activeTab === tab ? '#1a1a1a' : 'transparent',
              color: activeTab === tab ? '#e5e5e5' : '#666',
              border: 'none',
              borderBottom: activeTab === tab ? '2px solid #3b82f6' : '2px solid transparent',
              cursor: 'pointer',
              fontSize: '13px',
              fontFamily: 'inherit',
              fontWeight: activeTab === tab ? 600 : 400,
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {data ? (
        <>
          {activeTab === 'detection' && (
            <>
              <StatsBar data={data} />
              <TimelineChart
                data={data.timeline}
                threshold={THRESHOLD}
                onPointClick={handleTimelineClick}
              />
              <ProcessTable
                processes={data.processes}
                threshold={THRESHOLD}
                onProcessClick={handleProcessClick}
                hookedPids={data.hooked_pids}
              />
              <AlertHistory alerts={data.alerts} onDetailClick={handleAlertDetail} />
            </>
          )}
          {activeTab === 'resources' && (
            <ResourcePage data={data} timeline={data.timeline} />
          )}
        </>
      ) : (
        <div style={{ padding: '48px', textAlign: 'center', color: '#666' }}>
          Connecting to TRACE backend...
        </div>
      )}

      {selectedProcess && (
        <ProcessDetail
          process={selectedProcess}
          allProcesses={data?.processes ?? []}
          onClose={() => setSelectedProcess(null)}
        />
      )}

      <footer style={{
        padding: '12px 24px', borderTop: '1px solid #222',
        color: '#444', fontSize: '11px', textAlign: 'center',
      }}>
        TRACE - Token-based Ransomware Analysis via Continuous eBPF
      </footer>
    </div>
  )
}

export default App
