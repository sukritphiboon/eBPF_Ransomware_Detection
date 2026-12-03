import unittest
import os
import json
from unittest.mock import patch, MagicMock
import utils  # Import โมดูลที่ต้องการทดสอบ

class TestUtils(unittest.TestCase):

    def setUp(self):
        # สร้างไฟล์จำลองสำหรับทดสอบ send_report
        self.test_file = "temp_test_report.html"
        with open(self.test_file, "w") as f:
            f.write("<html><body>Test Content</body></html>")

    def tearDown(self):
        # ลบไฟล์จำลองหลังทดสอบเสร็จ
        if os.path.exists(self.test_file):
            os.remove(self.test_file)

    # --- 1. ทดสอบการส่ง Notification (Discord & Line) ---
    @patch('utils.urllib.request.urlopen')
    @patch('utils.socket.gethostname')
    def test_send_notification(self, mock_gethostname, mock_urlopen):
        """ทดสอบว่าส่ง Request ไปยัง Discord และ Line ได้ถูกต้อง"""
        mock_gethostname.return_value = "TEST-HOST"
        msg = "Test Message"
        discord_url = "http://discord.fake/webhook"
        line_token = "fake_line_token"

        # เรียกฟังก์ชัน
        utils.send_notification(msg, discord_url, line_token)

        # ตรวจสอบจำนวนครั้งที่เรียก urlopen (ควรเป็น 2 ครั้ง: Discord + Line)
        self.assertEqual(mock_urlopen.call_count, 2)

        # ดึง Arguments ที่ส่งไปทั้งหมด
        calls = mock_urlopen.call_args_list

        # เช็ค Discord Request
        discord_req = calls[0][0][0] # Argument ตัวแรกของการเรียกครั้งแรก
        self.assertEqual(discord_req.full_url, discord_url)
        self.assertEqual(discord_req.headers['Content-type'], 'application/json')
        expected_payload = json.dumps({"content": "🖥️ [TEST-HOST] Test Message"}).encode('utf-8')
        self.assertEqual(discord_req.data, expected_payload)

        # เช็ค Line Request
        line_req = calls[1][0][0] # Argument ตัวแรกของการเรียกครั้งที่สอง
        self.assertEqual(line_req.full_url, "https://notify-api.line.me/api/notify")
        self.assertEqual(line_req.headers['Authorization'], f'Bearer {line_token}')
        self.assertIn(b'message', line_req.data)

    # --- 2. ทดสอบการสร้าง Report HTML ---
    def test_generate_html_report(self):
        """ทดสอบว่าไฟล์ HTML Report ถูกสร้างและมีข้อมูลถูกต้อง"""
        history = [
            {"Timestamp": "10:00", "Family": "WannaCry", "Set": "Set1", "Status": "Success", "Duration": "5 min"},
            {"Timestamp": "10:10", "Family": "WannaCry", "Set": "Set2", "Status": "Fail", "Duration": "1 min"},
            {"Timestamp": "10:20", "Family": "Ryuk", "Set": "Set1", "Status": "Success", "Duration": "10 min"},
        ]
        output_file = "test_summary_report.html"
        
        try:
            utils.generate_html_report(history, output_file)
            
            # ตรวจสอบว่าไฟล์ถูกสร้างขึ้นจริง
            self.assertTrue(os.path.exists(output_file))
            
            # ตรวจสอบเนื้อหาในไฟล์
            with open(output_file, 'r', encoding='utf-8') as f:
                content = f.read()
                self.assertIn("Malware Orchestrator Summary Report", content)
                self.assertIn("WannaCry", content) # ต้องมีชื่อ Malware
                self.assertIn("Ryuk", content)
                self.assertIn("50.0%", content) # Success Rate ของ WannaCry (1/2)
                self.assertIn("100.0%", content) # Success Rate ของ Ryuk (1/1)
        finally:
            if os.path.exists(output_file):
                os.remove(output_file)

    def test_generate_html_report_empty(self):
        """ทดสอบกรณีไม่มีข้อมูล (Empty History)"""
        # ไม่ควร Error และไม่ควรสร้างไฟล์ (หรือแค่ print warning)
        utils.generate_html_report([], "empty_report.html")
        self.assertFalse(os.path.exists("empty_report.html"))

    # --- 3. ทดสอบฟังก์ชันส่ง Report (File Upload) ---
    @patch('utils.requests.post')
    @patch('utils.send_notification')
    def test_send_report(self, mock_send_notif, mock_post):
        """ทดสอบว่าส่งไฟล์ไป Discord และแจ้งเตือน Line"""
        discord_url = "http://discord.fake/webhook"
        line_token = "fake_line_token"

        utils.send_report(self.test_file, discord_url, line_token)

        # เช็ค Discord Upload (requests.post)
        self.assertTrue(mock_post.called)
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], discord_url)
        self.assertIn('files', kwargs)
        self.assertIn('file', kwargs['files'])
        self.assertEqual(kwargs['files']['file'][0], self.test_file)

        # เช็ค Line Notification (ต้องถูกเรียกเพราะเราใส่ Token)
        self.assertTrue(mock_send_notif.called)
        call_args = mock_send_notif.call_args
        # เช็คว่าข้อความแจ้งเตือนมีชื่อไฟล์อยู่
        self.assertIn(self.test_file, call_args[0][0])
        self.assertEqual(call_args[1]['line_token'], line_token)

if __name__ == '__main__':
    unittest.main()