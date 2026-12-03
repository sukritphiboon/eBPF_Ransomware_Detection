export interface ProcessInfo {
  pid: number
  ppid: number
  comm: string
  prob: number
  events: number
  chunks: number
  write_mb: number
  elapsed: number
  alerted: boolean
  consecutive_high: number
  suppressed: boolean
  read_count: number
  write_count: number
  rename_count: number
  connections?: { ip: string; port: number; ts: number }[]
  dns_queries?: { ip: string; ts: number }[]
}

export interface AlertRecord {
  timestamp: number
  pid: number
  comm: string
  cmdline?: string
  prob: number
  events_processed: number
  chunks_processed?: number
  write_bytes: number
  elapsed_sec: number
  action: string
  source?: string
  read_count?: number
  write_count?: number
  rename_count?: number
  ppid?: number
  files_affected?: number
  files_encrypted?: string[]
  files_written_only?: string[]
  ransom_notes?: string[]
  files_targeted?: string[]
  summary?: {
    encrypted: number
    written_only: number
    ransom_notes: number
    targeted_not_encrypted: number
  }
}

export interface TimelinePoint {
  t: number
  rate: number
  pids: number
  max_prob: number
  write_mbps: number
  read_mbps: number
  top_writer_pid: number | null
  top_writer_comm: string | null
  top_reader_pid: number | null
  top_reader_comm: string | null
  cpu_pct: number
  top_pid: number | null
  top_comm: string | null
  lost: number
  alerts: number
  rss_mb: number
}

export interface DashboardSnapshot {
  snapshot_enabled: boolean
  total_events: number
  total_hooked: number
  hooked_pids: number
  lost_events: number
  rate: number
  uptime: string
  uptime_sec: number
  active_pids: number
  alert_count: number
  has_active_alert: boolean
  processes: ProcessInfo[]
  alerts: AlertRecord[]
  filtered_processes: { comm: string; events: number }[]
  filtered_total: number
  drop_by_pid: { pid: number; comm: string; drops: number }[]
  timeline: TimelinePoint[]
  resources: {
    rss_mb: number
    cpu_user: number
    cpu_sys: number
    cpu_total: number
    cpu_pct: number
    cpu_cores: number
  }
}
