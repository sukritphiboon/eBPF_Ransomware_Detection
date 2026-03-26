import { useEffect, useRef, useState, useCallback } from 'react'
import type { DashboardSnapshot } from '../types'

type ConnectionStatus = 'connecting' | 'connected' | 'disconnected'

export function useWebSocket() {
  const [data, setData] = useState<DashboardSnapshot | null>(null)
  const [status, setStatus] = useState<ConnectionStatus>('connecting')
  const wsRef = useRef<WebSocket | null>(null)
  const retryRef = useRef(200)  // start fast (200ms)
  const mountedRef = useRef(true)

  const connect = useCallback(() => {
    if (!mountedRef.current) return

    // Close existing connection if any
    if (wsRef.current) {
      try { wsRef.current.close() } catch {}
      wsRef.current = null
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/events`)

    ws.onopen = () => {
      if (!mountedRef.current) return
      setStatus('connected')
      retryRef.current = 200  // reset to fast retry
    }

    ws.onmessage = (event) => {
      if (!mountedRef.current) return
      try {
        const parsed = JSON.parse(event.data)
        if (parsed.type === 'ping') return
        setData(parsed as DashboardSnapshot)
        setStatus('connected')
      } catch {
        // ignore parse errors
      }
    }

    ws.onclose = () => {
      if (!mountedRef.current) return
      setStatus('disconnected')
      wsRef.current = null
      // Fast reconnect: 200ms → 400ms → 800ms → max 3s
      const delay = retryRef.current
      retryRef.current = Math.min(delay * 2, 3000)
      setTimeout(connect, delay)
    }

    ws.onerror = () => {
      ws.close()
    }

    wsRef.current = ws
  }, [])

  // Fallback: if WebSocket is down, poll REST API
  useEffect(() => {
    const interval = setInterval(async () => {
      if (status === 'disconnected' && mountedRef.current) {
        try {
          const res = await fetch('/api/status')
          if (res.ok) {
            const snap = await res.json()
            setData(snap)
          }
        } catch {
          // server might be down
        }
      }
    }, 2000)  // poll every 2s when disconnected
    return () => clearInterval(interval)
  }, [status])

  useEffect(() => {
    mountedRef.current = true
    connect()
    return () => {
      mountedRef.current = false
      wsRef.current?.close()
    }
  }, [connect])

  return { data, status }
}
