"""
SWE486 – Phase 2 Local Deployment
Arabic City-Level Dialect Identification
Model: Ammar-alhaj-ali/arabic-MARBERT-dialect-identification-city
Now also saves per-text inference time, CPU%, and RAM%.
"""

import time, platform, psutil, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === 1. System Info ===
print("\n=== System Specifications ===")
print("Operating System:", platform.system(), platform.release())
print("Processor:", platform.processor())
print("CPU Cores:", psutil.cpu_count(logical=True))
print("Total RAM (GB):", round(psutil.virtual_memory().total / (1024**3), 1))
print("=================================\n")

# === 2. Load Model ===
MODEL = "Ammar-alhaj-ali/arabic-MARBERT-dialect-identification-city"
print(f"Loading model: {MODEL} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)
model.eval()
print("Model loaded successfully.\n")

# === 3. Input Dataset ===
texts = [
    # Short (10)
    "إزيك يا صاحبي؟ كله تمام؟",
    "مش فاضي دلوقتي، نتكلم بعدين.",
    "شلونك اليوم؟ الحر نار!",
    "تراني تعبان مره اليوم.",
    "كيفك؟ شو الأخبار؟",
    "عنجد الجو اليوم كتير حلو.",
    "واش راك؟ الجو زوين بزاف.",
    "ما كاين ضو فالدار اليوم.",
    "كيف حالك هذا الصباح؟",
    "أتمنى لك يوماً طيباً مليئاً بالنشاط.",

    # Medium (10)
    "النهارده الشغل كتير ومفيش وقت خالص للراحة.",
    "لسه راجع من الجامعة، اليوم كان متعب بصراحة.",
    "الجو مره حار والدوام خلاني أدوّخ.",
    "ما عندي وقت الحين، أكلمك بعدين إن شاء الله.",
    "كنت عم بدرس وبعدين طلعت لعند رفقاتي عالكافيه.",
    "ما بعرف ليش كل هالزحمة اليوم بالشوارع.",
    "البارح مشيت للسوق نشري الخضرة وكان الجو زوين بزاف.",
    "الدار خصها تصليح، المي تقطر من السقف.",
    "ذهبت إلى المكتبة صباحاً لقراءة بعض الكتب الجديدة.",
    "الجو معتدل هذا الأسبوع والعمل يسير بشكل جيد.",

    # Long (10)
    "النهارده صحيت بدري ونزلت الجامعة، الزحمة كانت فظيعة جداً، وبعد المحاضرة اتغدّينا كشري في وسط البلد.",
    "خلصت الشغل ورحت أزور أهلي، الجو كان حر والمي فُصلت، بس كله تمام الحمد لله.",
    "من الصبح وأنا أركض بين الدوام والمشاوير، الحر مره مزعج والرطوبة عالية جداً.",
    "بعد الدوام رحت للمول أشتري أغراض، المكيف خرب والحر نار، بس لحقت أرجع قبل الغروب.",
    "اليوم بكّير طلعت عالشغل، بعدين رحت لعند أصحابي نحضر الفيلم الجديد بالكافيه.",
    "عنجد هاليوم كان طويل، اجتمعت مع الزملاء ورجعنا عالبيت متأخرين.",
    "البارح خرجنا بكري، مشينا حتى السوق القديم، شرينا خضرة وفواكه طازة ورجعنا للدار نطبخو العشاء.",
    "نهار الأحد كان عامر، نضّفنا الدار وجدّدنا الأثاث ورجعنا فرحانين بزاف.",
    "في الصباح الباكر خرجت إلى السوق لشراء الفواكه، ثم عدت إلى المنزل قبل الذهاب إلى العمل.",
    "أدرس اللغة العربية منذ عامين وأحب قراءة الشعر العربي في المساء."
]
print(f"Total inputs: {len(texts)}\n")

# === 4. Run Inference & Record CPU/RAM/Time ===
results = []
groups = {"Short": texts[:10], "Medium": texts[10:20], "Long": texts[20:30]}
group_timestamps = []

print("Running inference...\n")

for label, text_list in groups.items():
    print(f"\n▶ Running {label} group ({len(text_list)} texts)")
    start_time_str = time.strftime("%H:%M:%S", time.localtime())
    t_start = time.time()

    for i, text in enumerate(text_list, 1):
        t0 = time.time()
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            pred_id = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_id].item()

        elapsed = round(time.time() - t0, 3)
        cpu_usage = psutil.cpu_percent(interval=0.3)
        ram_usage = psutil.virtual_memory().percent

        results.append({
            "Group": label,
            "Text_ID": f"{label}_{i}",
            "Input Text": text,                 
            "Predicted City": model.config.id2label[pred_id],
            "Confidence": round(confidence, 3),
            "Inference Time (s)": elapsed,
            "CPU (%)": cpu_usage,
            "RAM (%)": ram_usage
        })

        print(f"[{label}_{i}] {elapsed:>5.3f}s | CPU {cpu_usage:>5.1f}% | RAM {ram_usage:>5.1f}%")

    t_end = time.time()
    end_time_str = time.strftime("%H:%M:%S", time.localtime())
    total_time = round(t_end - t_start, 3)
    print(f"{label} done → {start_time_str} → {end_time_str} | Execution Time: {total_time:.3f}s")

    group_timestamps.append({"Group": label, "Start": start_time_str, "End": end_time_str, "Execution Time (s)": total_time})
    time.sleep(1)

# === Save per-text results ===
df_texts = pd.DataFrame(results)
df_texts.to_csv("arabic_dialect_results123.csv", index=False, encoding="utf-8-sig")
print("\n Saved per-text inference details → arabic_dialect_results486.csv")

# === 5. Load HWiNFO & Compute Power/Energy ===
def read_hwinfo_log(hwinfo_path):
    try:
        df = pd.read_csv(hwinfo_path, encoding="latin1", on_bad_lines="skip")
        df["CPU Package Power [W]"] = pd.to_numeric(df["CPU Package Power [W]"], errors="coerce")
        df = df.dropna(subset=["CPU Package Power [W]"])
        def time_to_sec(t):
            parts = str(t).split(":")
            if len(parts)==3:
                h,m,s=parts; return int(h)*3600+int(m)*60+float(s)
            elif len(parts)==2:
                m,s=parts; return int(m)*60+float(s)
            else: return float(t)
        df["Time_sec"]=df["Time"].astype(str).apply(time_to_sec)
        return df
    except Exception as e:
        print(" Error reading HWiNFO log:", e)
        return None

def compute_energy(df_hw, df_groups):
    results=[]
    for _,row in df_groups.iterrows():
        def t2s(t):
            parts=str(t).split(":")
            if len(parts)==3:
                h,m,s=parts; return int(h)*3600+int(m)*60+float(s)
            elif len(parts)==2:
                m,s=parts; return int(m)*60+float(s)
            else: return float(t)
        start_s=t2s(row["Start"]); end_s=t2s(row["End"])
        mask=(df_hw["Time_sec"]>=start_s-2)&(df_hw["Time_sec"]<=end_s+2)
        sub=df_hw.loc[mask]
        if sub.empty: avg_pwr,energy=0,0
        else:
            avg_pwr=sub["CPU Package Power [W]"].mean()
            energy=avg_pwr*row["Execution Time (s)"]
        results.append({
            "Group":row["Group"],
            "Execution Time (s)":round(row["Execution Time (s)"],3),
            "Avg Power (W)":round(avg_pwr,2),
            "Energy (J)":round(energy,2)
        })
    return pd.DataFrame(results)

# === 6. Run Energy Calculation ===
hwinfo_log="hwinfo_log123.csv"
df_groups=pd.DataFrame(group_timestamps)
df_hw=read_hwinfo_log(hwinfo_log)

if df_hw is not None:
    df_energy=compute_energy(df_hw,df_groups)
    print("\n=== Per-Group Execution, Power, and Energy Summary ===")
    print(df_energy.to_string(index=False))
    df_energy.to_csv("group_execution_power_energy.csv",index=False,encoding="utf-8-sig")
    print("\n Saved per-group summary → group_execution_power_energy.csv")
else:
    print("\n⚠️ Could not read HWiNFO log — power and energy not computed.")

print("\nDone ")
