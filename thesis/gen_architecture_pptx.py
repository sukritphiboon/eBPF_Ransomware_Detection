"""
Generate TRACE System Architecture as editable PowerPoint.
Each box is a separate shape — fully editable in PowerPoint.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

prs = Presentation()
prs.slide_width = Inches(16)
prs.slide_height = Inches(10)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

def add_box(left, top, width, height, fill_hex, border_hex, title, items,
            title_color='1E40AF', text_color='4B5563', border_width=Pt(2)):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill_hex)
    shape.line.color.rgb = RGBColor.from_string(border_hex)
    shape.line.width = border_width

    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = Pt(8)
    tf.margin_right = Pt(8)
    tf.margin_top = Pt(6)

    # Title
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = title
    run.font.size = Pt(11)
    run.font.bold = True
    run.font.color.rgb = RGBColor.from_string(title_color)
    run.font.name = 'Consolas'

    # Items
    for item in items:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(2)
        run = p.add_run()
        run.text = item
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(text_color)
        run.font.name = 'Consolas'

    return shape

def add_label(left, top, text, color='1F2937', size=14, bold=True):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(4), Inches(0.4))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = 'Consolas'

def add_arrow_label(left, top, text, color='6B7280', size=9):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(1.5), Inches(0.3))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run.font.name = 'Consolas'

# ── Title ──
add_label(4, 0.1, 'TRACE: System Architecture Overview', '1F2937', 20, True)

# ── KERNEL SPACE zone ──
kernel_zone = slide.shapes.add_shape(
    MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.3), Inches(0.7), Inches(15.4), Inches(2.8))
kernel_zone.fill.solid()
kernel_zone.fill.fore_color.rgb = RGBColor.from_string('EFF6FF')
kernel_zone.line.color.rgb = RGBColor.from_string('3B82F6')
kernel_zone.line.width = Pt(3)
kernel_zone.line.dash_style = 4  # dash

add_label(0.5, 0.8, 'KERNEL SPACE', '1D4ED8', 13)

add_box(0.6, 1.3, 7.5, 1.9, 'DBEAFE', '3B82F6',
        'eBPF VFS Probes (sensor_full.py)', [
    'Hooks: vfs_read | vfs_write | vfs_rename',
    'Captures: timestamp, PID, PPID,',
    '  opcode, size, offset, path (d0-d6), comm',
    'tracepoint: sched_process_exit (PID cleanup)',
])

add_box(8.6, 1.5, 6.6, 1.5, 'F0F9FF', '93C5FD',
        'Shared Ring Buffer', [
    'BPF_RINGBUF_OUTPUT',
    '16 MB shared (all CPUs)',
    'Per-CPU array (512B stack safe)',
], '2563EB')

add_arrow_label(7.6, 1.9, 'events', '3B82F6')

# ── GAP with ring_buffer_poll() label ──
add_label(5.5, 3.7, 'ring_buffer_poll()', '3B82F6', 10, True)

# ── USERSPACE zone ──
user_zone = slide.shapes.add_shape(
    MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.3), Inches(4.3), Inches(15.4), Inches(5.5))
user_zone.fill.solid()
user_zone.fill.fore_color.rgb = RGBColor.from_string('F0FDF4')
user_zone.line.color.rgb = RGBColor.from_string('16A34A')
user_zone.line.width = Pt(3)
user_zone.line.dash_style = 4

add_label(0.5, 4.4, 'USERSPACE (Python)', '15803D', 13)

# Row 1: Processing
add_box(0.6, 5.0, 3.3, 1.8, 'DCFCE7', '16A34A',
        'Event Filtering', [
    'Path: 7-level dentry (d0-d6)',
    'Disk prefix filter',
    'Blacklist + whitelist',
    'Process name decode',
], '15803D')

add_box(4.2, 5.0, 3.3, 1.8, 'DCFCE7', '16A34A',
        '10-bit Tokenizer', [
    'Token1: [0|dt(4)|sz(4)|op(1)]',
    'Token2: [1|off(6)|aux(3)]',
    'VOCAB_SIZE = 1,024',
    '2 tokens per I/O event',
], '15803D')

add_box(7.8, 5.0, 3.8, 1.8, 'EDE9FE', '7C3AED',
        'Stateful micro-LSTM', [
    'Embed(1024,128)->LSTM(128,64)',
    'FC(64,32)->FC(32,1)',
    '182,849 params',
    'CHUNK = 100 events',
], '6D28D9')

add_arrow_label(3.5, 5.6, 'events', '16A34A')
add_arrow_label(7.1, 5.6, 'tokens', '16A34A')

# Label between rows
add_arrow_label(5.5, 7.0, 'prob >= threshold', '7C3AED')

# Row 2: Detection + Response
add_box(0.6, 7.4, 3.5, 2.2, 'FEF3C7', 'D97706',
        '3-Layer Detection', [
    'L1: uLSTM prob >= 0.85',
    'L2: sustained 3 chunks (300 ev)',
    'L3: heuristic verification',
    '  trusted process: -0.3',
    '  system binary: -0.3',
    '  user data path: +0.1',
], '92400E')

add_box(4.4, 7.4, 3.5, 2.2, 'FEE2E2', 'DC2626',
        'Quarantine & Response', [
    'SIGSTOP (auto quarantine)',
    'File forensics:',
    '  Encrypted | Written-only',
    '  Ransom notes | Targeted (safe)',
    'Snapshot recovery',
    'Export CSV',
], '991B1B')

add_box(8.2, 7.4, 7.0, 2.2, 'E0F2FE', '0284C7',
        'Web Dashboard (Flask + React/TypeScript)', [
    'Real-time WebSocket (1 Hz updates)',
    'Timeline: Event Rate + Max Probability',
    'Process Table: ALERT / SUSPICIOUS / NORMAL',
    'Alert History + expandable file details',
    'Resource Monitor: CPU%, Memory RSS',
], '0C4A6E')

add_arrow_label(3.5, 8.2, 'ALERT', 'DC2626')
add_arrow_label(7.5, 8.2, 'state', '0284C7')

# ── Save ──
out = 'D:/MyProject/thesis/figures/fig3_2_system_architecture.pptx'
prs.save(out)
print(f'[OK] Saved: {out}')
