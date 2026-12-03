import json
import os
from pathlib import Path

# --- การตั้งค่า ---
PROFILE_PATH = Path(__file__).parent / "malware_profiles.json"

# Key ที่จำเป็นต้องมีใน Command Template เพื่อให้ Orchestrator ทำงานได้
REQUIRED_KEYS = ["{exec_name}"]
# Key ที่แนะนำให้มี (แต่ถ้าไม่มีอาจจะเป็นความตั้งใจของผู้ใช้)
RECOMMENDED_KEYS = ["{vm_real_source}", "{SSH_PASS}"]

def validate_json_file(file_path=None, silent=False):
    target_path = file_path if file_path else PROFILE_PATH
    if not silent: print(f"🔍 Checking file: {target_path.name}...")
    
    if not target_path.exists():
        msg = f"Error: File not found at {target_path}"
        if not silent: print(f"❌ {msg}")
        return False, [msg]

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        msg = f"JSON Syntax Error at Line {e.lineno}, Column {e.colno}: {e.msg}"
        if not silent: print(f"❌ {msg}")
        return False, [msg]
    except Exception as e:
        msg = f"Error reading file: {e}"
        if not silent: print(f"❌ {msg}")
        return False, [msg]

    errors = []
    warnings = []

    def check_template(context_name, template_str):
        if not isinstance(template_str, str):
            errors.append(f"[{context_name}] Template must be a string, got {type(template_str).__name__}")
            return
        
        # ตรวจสอบ Required Keys
        for key in REQUIRED_KEYS:
            if key not in template_str:
                errors.append(f"[{context_name}] Missing required placeholder: {key}")
        
        # ตรวจสอบ Recommended Keys
        for key in RECOMMENDED_KEYS:
            if key not in template_str:
                warnings.append(f"[{context_name}] Missing placeholder: {key} (Check if this is intentional)")
        
        # ตรวจสอบวงเล็บปีกกา {} ว่าครบคู่ไหม (เช็คเบื้องต้น)
        if template_str.count('{') != template_str.count('}'):
            warnings.append(f"[{context_name}] Unbalanced curly braces '{{}}'. Possible syntax error in Python format string.")

    # 1. ตรวจสอบโครงสร้างหลัก
    if "default_profile" not in data:
        errors.append("Missing top-level key: 'default_profile'")
    else:
        check_template("ROOT > default_profile", data["default_profile"])

    if "profiles" not in data:
        errors.append("Missing top-level key: 'profiles'")
    else:
        # 2. ตรวจสอบแต่ละ Family
        for family, config in data["profiles"].items():
            if "default" in config:
                check_template(f"Profile: {family} > default", config["default"])
            
            if "specific_hashes" in config:
                for h, tmpl in config["specific_hashes"].items():
                    check_template(f"Profile: {family} > Hash: {h[:8]}...", tmpl)

    # แสดงผลลัพธ์
    if not silent:
        print("\n" + "="*50)
        if errors:
            print(f"❌ VALIDATION FAILED ({len(errors)} errors)")
            for e in errors:
                print(f"   - {e}")
        else:
            print("✅ VALIDATION PASSED (JSON format is correct)")
            
        if warnings:
            print(f"\n⚠️ Warnings ({len(warnings)}):")
            for w in warnings:
                print(f"   - {w}")
        print("="*50)
    
    return (len(errors) == 0), errors + warnings

if __name__ == "__main__":
    validate_json_file()