import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import urllib.request
import urllib.parse
import requests
import socket
from datetime import datetime

# --- Utility Functions ---

def send_notification(message, discord_url=None, line_token=None):
    """ส่งแจ้งเตือนไปยัง Discord หรือ Line Notify"""
    try:
        hostname = socket.gethostname()
        full_message = f"🖥️ [{hostname}] {message}"

        if discord_url:
            resp = requests.post(discord_url, json={"content": full_message}, timeout=10)
            resp.raise_for_status()

        if line_token:
            resp = requests.post(
                "https://notify-api.line.me/api/notify",
                headers={'Authorization': f'Bearer {line_token}'},
                data={"message": full_message},
                timeout=10
            )
            resp.raise_for_status()
            
    except Exception as e:
        print(f"⚠️ ไม่สามารถส่งแจ้งเตือนได้: {e}")

def send_report(file_path, discord_url=None, line_token=None):
    """ส่งไฟล์รายงานไปยัง Discord และแจ้งเตือนทาง Line"""
    if not os.path.exists(file_path): return

    if discord_url:
        try:
            with open(file_path, 'rb') as f:
                files = {'file': (os.path.basename(file_path), f, 'text/html')}
                requests.post(discord_url, data={'content': '📊 **Malware Orchestrator Summary Report**'}, files=files)
            print(f"      📤 ส่งรายงาน HTML ไปยัง Discord สำเร็จ")
        except Exception as e:
            print(f"      ⚠️ ส่งรายงานไป Discord ไม่สำเร็จ: {e}")

    if line_token:
        send_notification(f"📊 สรุปผลการทำงานเสร็จสิ้น\n📄 ไฟล์รายงาน: {os.path.basename(file_path)}", line_token=line_token)

def generate_html_report(history, output_file):
    """สร้างรายงานสรุปผลรูปแบบ HTML พร้อมกราฟและตาราง"""
    if not history:
        print("⚠️ ไม่มีข้อมูลการรันเพื่อสร้างรายงาน")
        return

    df = pd.DataFrame(history)
    
    summary_data = []
    families = df['Family'].unique()
    for fam in families:
        fam_df = df[df['Family'] == fam]
        total = len(fam_df)
        success = len(fam_df[fam_df['Status'].str.contains("Success")])
        fail = len(fam_df[fam_df['Status'].str.contains("Fail")])
        success_rate = (success / total * 100) if total > 0 else 0
        summary_data.append({
            "Family": fam,
            "Total": total,
            "Success": success,
            "Fail": fail,
            "Rate (%)": f"{success_rate:.1f}%"
        })
    df_summary = pd.DataFrame(summary_data)

    plt.figure(figsize=(10, 5))
    x = np.arange(len(families))
    width = 0.35
    success_vals = [d['Success'] for d in summary_data]
    fail_vals = [d['Fail'] for d in summary_data]
    
    plt.bar(x - width/2, success_vals, width, label='Success', color='#28a745')
    plt.bar(x + width/2, fail_vals, width, label='Fail', color='#dc3545')
    plt.xlabel('Malware Family'); plt.ylabel('Rounds')
    plt.title('Execution Success vs Fail Rates')
    plt.xticks(x, families); plt.legend(); plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    img = BytesIO()
    plt.savefig(img, format='png', dpi=100)
    img.seek(0)
    chart_b64 = base64.b64encode(img.getvalue()).decode()
    plt.close()

    # [NEW] คำนวณ Network & PID stats สำหรับ report
    c2_count = 0
    avg_pids = 0
    if 'Net Alert' in df.columns:
        c2_count = int(df['Net Alert'].astype(str).str.contains('C2', na=False).sum())
    if 'PIDs' in df.columns:
        avg_pids = df['PIDs'].apply(lambda x: x if isinstance(x, (int, float)) else 0).mean()
    net_summary_html = f'<span class="net-alert">{c2_count} runs with C2 alert!</span>' if c2_count > 0 else '0 (all clean) ✅'

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Malware Orchestrator Report</title>
        <style>
            body {{ font-family: sans-serif; margin: 20px; background: #f8f9fa; }}
            .container {{ max-width: 1100px; margin: auto; background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
            h1 {{ text-align: center; color: #343a40; }}
            .summary-box {{ display: flex; gap: 20px; margin-bottom: 30px; }}
            .chart-box {{ flex: 1; text-align: center; }}
            .table-box {{ flex: 1; }}
            table {{ width: 100%; border-collapse: collapse; margin-bottom: 10px; }}
            th, td {{ padding: 10px; border: 1px solid #dee2e6; text-align: left; }}
            th {{ background: #007bff; color: white; }}
            tr:nth-child(even) {{ background: #f2f2f2; }}
            .status-success {{ color: #28a745; font-weight: bold; }}
            .status-fail {{ color: #dc3545; font-weight: bold; }}
            .net-alert {{ color: #dc3545; font-weight: bold; background: #fff3cd; }}
            .net-clean {{ color: #28a745; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Malware Orchestrator Summary Report</h1>
            <p style="text-align:center;">Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <hr>
            <div class="summary-box">
                <div class="chart-box">
                    <h3>Execution Overview</h3>
                    <img src="data:image/png;base64,{chart_b64}" style="max-width:100%;">
                </div>
                <div class="table-box">
                    <h3>Summary Statistics</h3>
                    {df_summary.to_html(index=False, border=0).replace('class="dataframe"', 'class="table"')}
                </div>
            </div>
            <h3>📡 Network & Process Summary</h3>
            <table class="table">
                <tr><th>Metric</th><th>Value</th></tr>
                <tr><td>Total Runs</td><td>{len(df)}</td></tr>
                <tr><td>Runs with Network Alert (C2 suspected)</td><td><b>{net_summary_html}</b></td></tr>
                <tr><td>Avg PIDs per run</td><td>{avg_pids:.1f}</td></tr>
            </table>
            <h3>📝 Detailed Execution Log</h3>
            {df.to_html(index=False, border=0, escape=False).replace('class="dataframe"', 'class="table"').replace('🔴 C2', '<span class="net-alert">🔴 C2</span>').replace('&lt;span', '<span').replace('&lt;/span&gt;', '</span>')}
        </div>
    </body>
    </html>
    """
    with open(output_file, "w", encoding="utf-8") as f: f.write(html)
    print(f"📊 Report saved to: {output_file}")

def build_process_lineage(df, proc_col):
    proc_map = {}
    unique_procs = df.drop_duplicates(subset=['PID'])
    for _, row in unique_procs.iterrows():
        ppid = row['PPID'] if 'PPID' in df.columns else 0
        proc_map[row['PID']] = {'name': row[proc_col], 'ppid': ppid}
    
    def get_path(pid):
        path, curr, visited = [], pid, set()
        while curr in proc_map and curr not in visited:
            path.append(str(proc_map[curr]['name']))
            visited.add(curr)
            curr = proc_map[curr]['ppid']
        return " -> ".join(reversed(path))
    return {pid: get_path(pid) for pid in proc_map.keys()}
