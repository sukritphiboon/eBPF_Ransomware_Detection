# Huawei FusionCompute by HTTP

## Overview

This template monitors Huawei FusionCompute 8.x virtualization platform via the VRM (Virtual Resource Manager) REST API over HTTPS.

It provides auto-discovery and monitoring of:
- **Hosts (CNA)** - CPU, memory, disk I/O, network, status
- **Virtual Machines** - CPU, memory, disk I/O, network, power state
- **Clusters** - CPU/memory allocation, host count, HA status
- **Datastores** - capacity, usage, utilization, status
- **Alarms** - critical, major, and minor alarm counts

## Requirements

| Requirement | Value |
|---|---|
| Zabbix version | 7.0 or higher |
| FusionCompute version | 8.0+ (tested on 8.9.0) |
| VRM REST API | Enabled (default: HTTPS port 7443) |
| Network access | Zabbix server/proxy must reach VRM on port 7443 |

## Setup

1. **Create a VRM user account** for Zabbix monitoring (read-only role recommended).

2. **Import the template** into Zabbix:
   - Go to Configuration > Templates > Import
   - Select `template_huawei_fusioncompute.yaml`

3. **Create a host** in Zabbix:
   - Set the **Host name** to the VRM hostname or IP
   - Set the **Interface** agent address to the VRM IP (used as `{HOST.CONN}`)
   - Link the template **Huawei FusionCompute by HTTP**

4. **Configure macros** on the host:
   - `{$FC.USER}` - VRM API username
   - `{$FC.PASSWORD}` - VRM API password (stored as Secret text)

5. Wait for discovery rules to run (default: 1 hour interval).

## Macros Used

| Macro | Default | Description |
|---|---|---|
| `{$FC.API.PORT}` | `7443` | VRM REST API HTTPS port |
| `{$FC.API.SCHEME}` | `https` | HTTP scheme |
| `{$FC.USER}` | `zabbix_readonly` | VRM API username |
| `{$FC.PASSWORD}` | *(empty)* | VRM API password (Secret text) |
| `{$FC.TOKEN.TTL}` | `1500` | Token refresh interval in seconds |
| `{$FC.CPU.UTIL.WARN}` | `80` | Host CPU warning threshold (%) |
| `{$FC.CPU.UTIL.HIGH}` | `90` | Host CPU high threshold (%) |
| `{$FC.MEM.UTIL.WARN}` | `80` | Host memory warning threshold (%) |
| `{$FC.MEM.UTIL.HIGH}` | `90` | Host memory high threshold (%) |
| `{$FC.DS.UTIL.WARN}` | `80` | Datastore utilization warning (%) |
| `{$FC.DS.UTIL.HIGH}` | `90` | Datastore utilization high (%) |
| `{$FC.VM.CPU.UTIL.WARN}` | `85` | VM CPU warning threshold (%) |
| `{$FC.VM.MEM.UTIL.WARN}` | `85` | VM memory warning threshold (%) |

## Collected Metrics

### VRM Level
| Item | Key | Update Interval |
|---|---|---|
| API health check | `fc.api.health` | 1m |
| Auth token | `fc.auth.token` | 25m |
| Critical alarms | `fc.alarms.critical` | 5m |
| Major alarms | `fc.alarms.major` | 5m |
| Minor alarms | `fc.alarms.minor` | 5m |

### Host (CNA) - Per Discovered Host
| Item | Key |
|---|---|
| CPU utilization (%) | `fc.host.cpu.util[{#HOST_URI}]` |
| Memory utilization (%) | `fc.host.mem.util[{#HOST_URI}]` |
| Disk read rate (Bps) | `fc.host.disk.read[{#HOST_URI}]` |
| Disk write rate (Bps) | `fc.host.disk.write[{#HOST_URI}]` |
| Network in (bps) | `fc.host.net.in[{#HOST_URI}]` |
| Network out (bps) | `fc.host.net.out[{#HOST_URI}]` |
| Status | `fc.host.status[{#HOST_URI}]` |

### VM - Per Discovered VM
| Item | Key |
|---|---|
| CPU utilization (%) | `fc.vm.cpu.util[{#VM_URI}]` |
| Memory utilization (%) | `fc.vm.mem.util[{#VM_URI}]` |
| Disk read rate (Bps) | `fc.vm.disk.read[{#VM_URI}]` |
| Disk write rate (Bps) | `fc.vm.disk.write[{#VM_URI}]` |
| Network in (bps) | `fc.vm.net.in[{#VM_URI}]` |
| Network out (bps) | `fc.vm.net.out[{#VM_URI}]` |
| Power state | `fc.vm.status[{#VM_URI}]` |

### Cluster - Per Discovered Cluster
| Item | Key |
|---|---|
| Total CPU (MHz) | `fc.cluster.cpu.total[{#CLUSTER_URI}]` |
| Used CPU (MHz) | `fc.cluster.cpu.used[{#CLUSTER_URI}]` |
| Total memory (bytes) | `fc.cluster.mem.total[{#CLUSTER_URI}]` |
| Used memory (bytes) | `fc.cluster.mem.used[{#CLUSTER_URI}]` |
| Host count | `fc.cluster.hosts.count[{#CLUSTER_URI}]` |
| HA enabled | `fc.cluster.ha[{#CLUSTER_URI}]` |

### Datastore - Per Discovered Datastore
| Item | Key |
|---|---|
| Total capacity (bytes) | `fc.ds.capacity.total[{#DS_URI}]` |
| Used space (bytes) | `fc.ds.capacity.used[{#DS_URI}]` |
| Free space (bytes) | `fc.ds.capacity.free[{#DS_URI}]` |
| Utilization (%) | `fc.ds.util[{#DS_URI}]` |
| Status | `fc.ds.status[{#DS_URI}]` |

## Triggers

| Trigger | Severity |
|---|---|
| VRM API is unreachable | Disaster |
| Critical alarm active | High |
| Major alarm active | Average |
| Host CPU > {$FC.CPU.UTIL.HIGH}% | High |
| Host CPU > {$FC.CPU.UTIL.WARN}% | Warning |
| Host Memory > {$FC.MEM.UTIL.HIGH}% | High |
| Host Memory > {$FC.MEM.UTIL.WARN}% | Warning |
| Host status is not normal | High |
| VM CPU > {$FC.VM.CPU.UTIL.WARN}% | Warning |
| VM Memory > {$FC.VM.MEM.UTIL.WARN}% | Warning |
| VM has been stopped | Warning |
| Datastore utilization > {$FC.DS.UTIL.HIGH}% | High |
| Datastore utilization > {$FC.DS.UTIL.WARN}% | Warning |
| Datastore status is abnormal | High |

## Architecture

```
Zabbix Server/Proxy
    |
    | HTTPS (port 7443)
    v
VRM (Virtual Resource Manager)
    |-- REST API: /service/session      (auth)
    |-- REST API: /service/sites        (site discovery)
    |-- REST API: .../hosts             (CNA discovery + metrics)
    |-- REST API: .../vms               (VM discovery + metrics)
    |-- REST API: .../clusters          (cluster info)
    |-- REST API: .../datastores        (storage info)
    `-- REST API: .../alarms            (alarm data)
```

## Known Issues / Limitations

- **Self-signed SSL certificate**: VRM uses a self-signed certificate by default. The template sets `ssl_verify_peer: NO` and `ssl_verify_host: NO`. For production, consider importing the VRM CA certificate into the Zabbix server's trust store and enabling verification.

- **Token expiration**: The default VRM session token expires after 30 minutes of inactivity. The template refreshes every 25 minutes (`{$FC.TOKEN.TTL}=1500`). If the Zabbix server is paused for >30 minutes, the next poll cycle will re-authenticate automatically.

- **API rate limiting**: FusionCompute VRM may limit concurrent API sessions. Ensure the monitoring account is dedicated and not shared with other tools.

- **Monitor endpoint response format**: The JSONPath expressions for metric extraction (e.g., `$.items[?(@.metricId=="cpu_usage")].value`) are based on the documented FusionCompute 8.x API response structure. If your VRM version uses different field names, adjust the preprocessing steps accordingly.

- **Large VM environments**: If your environment has hundreds of VMs, consider increasing discovery intervals or using LLD filters to limit monitored VMs.

## References

- [Huawei FusionCompute Product Page](https://support.huawei.com/enterprise/en/cloud-computing/fusioncompute-pid-8576912)
- [Zabbix HTTP Agent Documentation](https://www.zabbix.com/documentation/7.0/en/manual/config/items/itemtypes/http)
- [Zabbix LLD Documentation](https://www.zabbix.com/documentation/7.0/en/manual/discovery/low_level_discovery)
