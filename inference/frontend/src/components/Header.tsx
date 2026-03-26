type Props = {
  status: 'connecting' | 'connected' | 'disconnected'
  hasAlert: boolean
}

export function Header({ status, hasAlert }: Props) {
  const dotColor = status !== 'connected'
    ? '#666'
    : hasAlert
      ? '#ef4444'
      : '#22c55e'

  const statusText = status !== 'connected'
    ? 'Disconnected'
    : hasAlert
      ? 'ALERT'
      : 'Monitoring'

  return (
    <header style={{
      display: 'flex', justifyContent: 'space-between', alignItems: 'center',
      padding: '16px 24px', borderBottom: '1px solid #333',
    }}>
      <div>
        <h1 style={{ margin: 0, fontSize: '20px', fontWeight: 700 }}>
          TRACE <span style={{ fontWeight: 400, color: '#999', fontSize: '14px' }}>
            Ransomware Detection Dashboard
          </span>
        </h1>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <span style={{
          width: '12px', height: '12px', borderRadius: '50%',
          backgroundColor: dotColor, display: 'inline-block',
          boxShadow: hasAlert ? '0 0 8px #ef4444' : 'none',
          animation: hasAlert ? 'pulse 1s infinite' : 'none',
        }} />
        <span style={{ color: dotColor, fontSize: '14px', fontWeight: 600 }}>
          {statusText}
        </span>
      </div>
    </header>
  )
}
