"""
Multimodal Decision Support Engine for Edge-AIoT Kangkung System.
Uses clear, familiar terminology ("Umur ... Hari") instead of technical abbreviations.
"""

from typing import Any, Dict, List, Optional


def get_hst_phase_info(hst: int) -> Dict[str, Any]:
    """Return growth phase details and recommended watering schedule based on plant age in days."""
    hst = max(1, int(hst))
    if hst <= 7:
        return {
            "hst": hst,
            "phase_name": "Fase Bibit (Umur 1–7 Hari)",
            "phase_short": "Fase Bibit",
            "watering_freq": "3x Sehari (Pagi 07.00, Siang 11.30, Sore 15.30)",
            "target_soil_moisture": "60% – 75% (Butuh Tanah Lembab Tinggi)",
            "chemical_restriction": False,
            "note": "Akar masih sangat dangkal (1–3 cm). Jaga tanah lapisan atas agar tidak kering.",
        }
    elif hst <= 15:
        return {
            "hst": hst,
            "phase_name": "Fase Remaja (Umur 8–15 Hari)",
            "phase_short": "Fase Remaja",
            "watering_freq": "2x Sehari (Pagi 07.30 & Sore 15.30)",
            "target_soil_moisture": "50% – 70% (Kelembapan Sedang)",
            "chemical_restriction": False,
            "note": "Daun mulai rimbun. Hindari menyiram daun di atas jam 17.00 agar tidak memicu jamur.",
        }
    else:
        return {
            "hst": hst,
            "phase_name": "Fase Siap Panen (Umur ≥ 16 Hari)",
            "phase_short": "Siap Panen",
            "watering_freq": "1x Sehari (Pagi 08.00 pada area akar)",
            "target_soil_moisture": "45% – 65% (Jaga Daun Tetap Kering)",
            "chemical_restriction": True,
            "note": "Batas aman masa panen: Dilarang menyemprot pestisida kimia. Jika muncul penyakit >5%, segera Panen Dini.",
        }


def detect_post_rain_heat_spike(
    current_temp: float,
    current_rh: float,
    recent_window: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Detect 'Habis Hujan Langsung Panas' (Post-Rain Heat Spike) using 6-hour rolling window.
    """
    if not recent_window:
        max_rh_6h = current_rh
        min_temp_6h = current_temp
    else:
        max_rh_6h = max([float(r.get("humidity", current_rh)) for r in recent_window] + [current_rh])
        min_temp_6h = min([float(r.get("temperature", current_temp)) for r in recent_window] + [current_temp])

    rh_drop = round(max_rh_6h - current_rh, 1)
    temp_rise = round(current_temp - min_temp_6h, 1)

    # Deteksi kondisi pemicu jamur:
    # 1. Siklus Lonjakan Siklik: RH pernah > 85%, lalu suhu saat ini >= 30.0°C dan RH turun >= 15%
    # 2. Kondisi Seketika (Instantaneous High-Risk): Suhu saat ini >= 29.5°C dengan kelembaban saat ini >= 85%
    #    (uap panas-lembab ekstrim langsung aktif dan terdeteksi meskipun sistem baru menyala / cold start)
    is_spike = ((max_rh_6h > 85.0) and (current_temp >= 30.0) and (rh_drop >= 15.0)) or (
        (current_rh >= 85.0) and (current_temp >= 29.5)
    )

    if is_spike:
        if current_rh >= 85.0 and current_temp >= 29.5:
            summary = (
                f"Peringatan Cuaca Seketika: Suhu udara panas ({current_temp:.1f}°C) disertai kelembapan jenuh ({current_rh:.0f}%). "
                "Kondisi panas-lembab ekstrim ini sangat memicu perkecambahan spora jamur Karat Putih (Brontok)."
            )
        else:
            summary = (
                f"Terdeteksi cuaca 'Habis Hujan/Lembab Langsung Panas'! Kelembapan udara sempat mencapai {max_rh_6h:.0f}% "
                f"lalu disusul suhu panas {current_temp:.1f}°C. Kondisi ini memicu jamur Karat Putih (Brontok) dalam <24 jam."
            )
    elif max_rh_6h > 85.0 and current_temp >= 28.5:
        summary = (
            f"Udara sempat sangat lembab ({max_rh_6h:.0f}%) dengan suhu {current_temp:.1f}°C. "
            "Jaga sirkulasi udara dan hindari menyiram tanaman di malam hari."
        )
    else:
        summary = (
            f"Cuaca kebun stabil (Suhu saat ini {current_temp:.1f}°C). "
            "Risiko pemicu jamur dari faktor cuaca rendah."
        )

    return {
        "is_spike": is_spike,
        "max_rh_6h": round(max_rh_6h, 1),
        "rh_drop": rh_drop,
        "temp_rise": temp_rise,
        "summary": summary,
    }


def categorize_severity(severity_pct: float) -> str:
    if severity_pct <= 0.0:
        return "Sehat (0%)"
    elif severity_pct <= 5.0:
        return "Gejala Ringan (0.1% – 5.0%)"
    elif severity_pct <= 15.0:
        return "Kerusakan Sedang (5.1% – 15.0%)"
    elif severity_pct <= 30.0:
        return "Kerusakan Berat (15.1% – 30.0%)"
    else:
        return "Kerusakan Sangat Berat (> 30.0%)"


_DISEASE_CAUSE_PROFILES: Dict[str, Dict[str, str]] = {
    "brontok": {
        "disease_key": "brontok",
        "disease_name": "Karat Putih / Brontok (White Blister - Albugo)",
        "primary_agent": (
            "Organisme oomycete / jamur air Albugo ipomoeae-aquaticae "
            "(menyerang stomata bawah daun lalu memecah menjadi bintil spora putih seperti kapur)."
        ),
        "weather_trigger": (
            "Perubahan cuaca ekstrem: udara sangat panas terik yang tiba-tiba diguyur hujan deras, "
            "atau hujan/embun malam lembap (RH > 80%) yang langsung disusul terik matahari. "
            "Uap air panas-lembap yang terperangkap di bawah daun membuat zoospora/sporangia Albugo berkecambah cepat "
            "dan memunculkan bintil brontok dalam 24-48 jam."
        ),
        "field_factors": (
            "Jarak tanam terlalu rapat sehingga sirkulasi angin terhambat, serta penyiraman dari atas daun pada sore atau malam hari."
        ),
    },
    "klorosis": {
        "disease_key": "klorosis",
        "disease_name": "Klorosis / Daun Menguning (Yellow Leaf)",
        "primary_agent": (
            "Gangguan sintesis klorofil (zat hijau daun) akibat defisiensi hara (terutama Nitrogen, Zat Besi, atau Magnesium), "
            "stres perakaran, maupun fase awal serangan patogen."
        ),
        "weather_trigger": (
            "Cuaca ekstrem: panas terik berkepanjangan yang memicu penguapan tinggi hingga akar stres kekeringan, "
            "atau hujan deras terus-menerus yang menggenangi bedengan, mengurangi oksigen akar, dan melunturkan hara Nitrogen (leaching). "
            "Peralihan mendadak dari panas ke hujan lebat juga memicu stres osmotik tanaman."
        ),
        "field_factors": (
            "Lembab tanah lapisan atas terlalu kering (< 35%) atau terlalu becek/tergenang, serta pemupukan Nitrogen belum merata."
        ),
    },
    "bercak_coklat": {
        "disease_key": "bercak_coklat",
        "disease_name": "Bercak Coklat / Busuk Daun (Brown Rust / Cercospora)",
        "primary_agent": (
            "Infeksi cendawan nekrotrofik Cercospora sp., Rhizoctonia solani, dan jamur karat daun "
            "yang merusak jaringan sel daun hingga mengering berwarna coklat tua."
        ),
        "weather_trigger": (
            "Hujan deras disertai percikan air tanah (rain splash) yang melontarkan spora jamur dari tanah ke daun, "
            "diikuti udara hangat dan sangat lembap setelah hujan (suhu 26-32 C, RH > 80%) sehingga spora mudah menembus jaringan daun."
        ),
        "field_factors": (
            "Drainase bedengan tergenang, sisa daun sakit tertinggal di tanah, dan penyiraman bertekanan tinggi ke permukaan tanah."
        ),
    },
}


def _build_single_cause_entry(
    key: str,
    soil_moisture: float,
    post_rain_heat_spike: bool,
    surface_label: Optional[str] = None,
) -> Dict[str, Any]:
    profile = _DISEASE_CAUSE_PROFILES[key]
    soil_extra = ""
    if key == "klorosis" and soil_moisture < 35.0:
        soil_extra = f" Catatan sensor: Lembab Tanah rendah ({soil_moisture:.0f}%), memperkuat dugaan stres air/hara."
    elif key == "brontok" and post_rain_heat_spike:
        soil_extra = " Catatan sensor: Pola cuaca 'Habis Hujan Langsung Panas' terdeteksi dan memicu pelepasan spora Albugo."

    return {
        "surface_label": surface_label or "Daun",
        "disease_key": profile["disease_key"],
        "disease_name": profile["disease_name"],
        "primary_agent": profile["primary_agent"],
        "weather_trigger": profile["weather_trigger"] + soil_extra,
        "field_factors": profile["field_factors"],
    }


def _normalize_surface_key(raw_key: Optional[str]) -> Optional[str]:
    if not raw_key:
        return None
    if raw_key in ("brontok", "klorosis", "bercak_coklat"):
        return raw_key
    if raw_key == "brontok_symptomatic":
        return "brontok"
    if raw_key == "bercak_coklat_symptomatic":
        return "bercak_coklat"
    return None


def _extract_disease_keys(
    pathogen_detected: str,
    top_disease_key: Optional[str] = None,
    bottom_disease_key: Optional[str] = None,
) -> List[tuple]:
    """
    Return ordered list of (key, surface_label) for the 3 detected disease classes.
    Unifies secondary yellowing/chlorosis caused by Brontok (Albugo) or Cercospora on the opposite face
    into a single primary pathogen explanation.
    """
    t_key = _normalize_surface_key(top_disease_key)
    b_key = _normalize_surface_key(bottom_disease_key)
    valid_keys = ("brontok", "klorosis", "bercak_coklat")
    items: List[tuple] = []

    if t_key in valid_keys or b_key in valid_keys:
        pair_set = {k for k in (t_key, b_key) if k in valid_keys}
        if pair_set == {"brontok", "klorosis"}:
            return [("brontok", "Permukaan Atas & Bawah (Primer: Brontok / Albugo)")]
        if pair_set == {"bercak_coklat", "klorosis"}:
            return [("bercak_coklat", "Permukaan Atas & Bawah (Primer: Bercak Coklat / Cercospora)")]
        if t_key in valid_keys and b_key in valid_keys:
            if t_key == b_key:
                items.append((t_key, "Permukaan Atas & Bawah"))
            else:
                items.append((t_key, "Permukaan Atas (Adaxial)"))
                items.append((b_key, "Permukaan Bawah (Abaxial)"))
            return items
        if t_key in valid_keys:
            return [(t_key, "Permukaan Atas (Adaxial)")]
        return [(b_key, "Permukaan Bawah (Abaxial)")]

    p_low = (pathogen_detected or "").lower()
    if any(k in p_low for k in ("bercak coklat", "busuk daun", "brown rust", "cercospora", "nekrosis")):
        items.append(("bercak_coklat", "Daun"))
    if any(k in p_low for k in ("karat putih", "brontok", "white blister", "albugo")):
        items.append(("brontok", "Daun"))
    if not items and any(k in p_low for k in ("menguning", "klorosis", "yellow leaf", "chlorosis")):
        items.append(("klorosis", "Daun"))
    return items


def get_disease_cause_info(
    pathogen_detected: str,
    temperature: float,
    humidity: float,
    soil_moisture: float,
    post_rain_heat_spike: bool = False,
    top_disease_key: Optional[str] = None,
    bottom_disease_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Provide agronomic etiology and extreme-weather trigger explanation
    exclusively for the 3 detected kangkung disease classes (supports mixed top vs bottom infections).
    Returns a clean non-disease status for Healthy leaves.
    """
    sensor_notes = [
        f"Suhu {temperature:.1f} C",
        f"RH Udara {humidity:.0f}%",
        f"Lembab Tanah {soil_moisture:.0f}%",
    ]
    if post_rain_heat_spike:
        sensor_notes.append("Pemicu aktif: lonjakan panas pasca-hujan/lembap tinggi")

    key_pairs = _extract_disease_keys(pathogen_detected, top_disease_key, bottom_disease_key)
    if not key_pairs:
        return {
            "is_mixed": False,
            "disease_key": "sehat",
            "disease_name": "Tidak Ada Penyakit (Daun Sehat)",
            "primary_agent": "Tidak ada patogen terdeteksi pada permukaan atas maupun bawah daun.",
            "weather_trigger": (
                "Cuaca terpantau waspada perubahan suhu-lembap pasca hujan; pertahankan sirkulasi udara kebun."
                if post_rain_heat_spike
                else "Mikroklimat saat ini tidak memicu lesi penyakit pada daun."
            ),
            "field_factors": "Penjelasan penyebab penyakit hanya ditampilkan apabila terdeteksi salah satu dari 3 penyakit target.",
            "sensor_context": " | ".join(sensor_notes),
            "causes": [],
            "summary": (
                "Daun terdeteksi sehat (0% kerusakan). Penjelasan penyebab penyakit hanya berlaku untuk "
                "3 kelas penyakit (Karat Putih/Brontok, Daun Menguning/Klorosis, atau Bercak Coklat/Nekrosis)."
            ),
        }

    causes_list = [
        _build_single_cause_entry(k, soil_moisture, post_rain_heat_spike, surface_label=lbl)
        for k, lbl in key_pairs
    ]
    sensor_str = " | ".join(sensor_notes)

    if len(causes_list) == 1:
        c0 = causes_list[0]
        return {
            "is_mixed": False,
            "disease_key": c0["disease_key"],
            "disease_name": c0["disease_name"],
            "primary_agent": c0["primary_agent"],
            "weather_trigger": c0["weather_trigger"],
            "field_factors": c0["field_factors"],
            "sensor_context": sensor_str,
            "causes": causes_list,
            "summary": (
                f"Penyebab Utama: {c0['primary_agent']} "
                f"Pemicu Cuaca Ekstrem: {c0['weather_trigger']}"
            ),
        }

    combined_names = " + ".join(f"{c['surface_label']}: {c['disease_name']}" for c in causes_list)
    combined_agents = " | ".join(f"[{c['surface_label']}] {c['primary_agent']}" for c in causes_list)
    combined_triggers = " | ".join(f"[{c['surface_label']}] {c['weather_trigger']}" for c in causes_list)
    combined_factors = " | ".join(f"[{c['surface_label']}] {c['field_factors']}" for c in causes_list)
    return {
        "is_mixed": True,
        "disease_key": "campuran",
        "disease_name": combined_names,
        "primary_agent": combined_agents,
        "weather_trigger": combined_triggers,
        "field_factors": combined_factors,
        "sensor_context": sensor_str,
        "causes": causes_list,
        "summary": f"Infeksi Ganda Atas & Bawah -> {combined_agents} Pemicu: {combined_triggers}",
    }


def _resolve_primary_disease_key(
    pathogen_detected: str,
    top_disease_key: Optional[str] = None,
    bottom_disease_key: Optional[str] = None,
) -> str:
    """Resolve canonical disease bucket ('brontok', 'klorosis', 'bercak_coklat', 'campuran', or 'umum')."""
    key_pairs = _extract_disease_keys(pathogen_detected, top_disease_key, bottom_disease_key)
    if len(key_pairs) > 1:
        return "campuran"
    if len(key_pairs) == 1:
        return key_pairs[0][0]
    return "umum"


def _build_sensor_risk_clauses(
    temperature: float,
    humidity: float,
    soil_moisture: float,
    post_rain_heat_spike: bool,
    topsoil_dry: bool,
) -> tuple:
    """Build concise, sensor-backed weather and soil clauses for decision reasoning."""
    if post_rain_heat_spike:
        weather_clause = (
            f" disertai kondisi sensor lembap-panas ekstrem (suhu {temperature:.1f}°C, RH {humidity:.0f}%)"
        )
    elif humidity >= 80.0:
        weather_clause = f" disertai kelembapan udara tinggi ({humidity:.0f}%)"
    else:
        weather_clause = f" pada mikroklimat suhu {temperature:.1f}°C dan RH {humidity:.0f}%"

    if topsoil_dry:
        soil_clause = f" dan diperkuat sensor tanah lapisan atas kering ({soil_moisture:.0f}%)"
    elif soil_moisture >= 80.0:
        soil_clause = f" dan tanah terpantau sangat jenuh/basah ({soil_moisture:.0f}%)"
    else:
        soil_clause = f" pada kondisi lembab tanah {soil_moisture:.0f}%"

    return weather_clause, soil_clause


def _build_disease_specific_decision(
    stage_mode: str,
    disease_key: str,
    severity_top: float,
    severity_bottom: float,
    severity_final: float,
    pathogen_detected: str,
    hst: int,
    sev_cat: str,
    water_note: str,
    weather_clause: str,
    soil_clause: str,
) -> Dict[str, Any]:
    """Generate disease-tailored decision reasoning, title, steps, and economic impact."""
    sev_detail = f"Atas: {severity_top:.1f}%, Bawah: {severity_bottom:.1f}%, Total: {severity_final:.1f}%"

    if stage_mode == "young_early":
        specs = {
            "brontok": {
                "title": "GEJALA AWAL KARAT PUTIH (BRONTOK) — RAWAT TERARAH BAWAH DAUN",
                "rec": (
                    f"Terdeteksi bintil spora putih Albugo ringan ({sev_detail}) pada tanaman Umur {hst} Hari"
                    f"{weather_clause}. Pustula di balik daun mudah pecah dan menulari daun muda lewat percikan air "
                    "maupun embusan angin bila dibiarkan, sehingga daun berbintil harus dipetik ke wadah tertutup."
                ),
                "steps": [
                    "Petik hati-hati daun yang berbintil putih kapur dan buang ke wadah tertutup (jangan digoyang di atas bedeng).",
                    "Semprotkan fungisida/agen hayati secara terarah terutama ke permukaan bawah daun rumpun bergejala.",
                    "Hentikan penyiraman kanopi pada sore atau malam hari agar zoospora Albugo tidak berkecambah.",
                    water_note,
                ],
                "impact": "Memutus pelepasan spora Albugo sejak dini untuk melindungi petak muda.",
            },
            "klorosis": {
                "title": "GEJALA AWAL KLOROSIS (MENGUNING) — KOREKSI NUTRISI & AKAR",
                "rec": (
                    f"Terdeteksi penguningan daun ringan ({sev_detail}) pada Umur {hst} Hari tanpa bintil spora putih "
                    f"maupun bercak nekrosis coklat{soil_clause}. Gejala ini mengarah pada gangguan klorofil akibat "
                    "kekurangan Nitrogen/Zat Besi atau stres akar awal, sehingga penanganannya perbaikan hara dan air, "
                    "bukan penyemprotan pestisida."
                ),
                "steps": [
                    "Periksa kecukupan pupuk Nitrogen/pupuk daun ringan sesuai fase bibit/remaja secara merata.",
                    "Pastikan kelembapan tanah lapisan atas (3–5 cm) stabil—tidak kekeringan maupun tergenang.",
                    "Belum perlu menyemprot fungisida/pestisida kimia karena belum ditemukan spora patogen; pantau ulang 2–3 hari.",
                    water_note,
                ],
                "impact": "Memulihkan hijau daun sejak dini & menghemat biaya pestisida yang tidak perlu.",
            },
            "bercak_coklat": {
                "title": "GEJALA AWAL BERCAK COKLAT (CERCOSPORA) — CEGAH PERCIKAN TANAH",
                "rec": (
                    f"Terdeteksi bercak nekrotik coklat awal ({sev_detail}) pada tanaman Umur {hst} Hari"
                    f"{weather_clause}. Cendawan Cercospora/Rhizoctonia mulai merusak jaringan daun dan sporanya mudah "
                    "terlontar dari tanah atau sisa daun melalui percikan air, sehingga sanitasi dan proteksi dini diperlukan."
                ),
                "steps": [
                    "Pangkas daun yang mulai berbercak coklat dan bersihkan serasah daun rontok di sekitar pangkal batang.",
                    "Siram perlahan tepat di pangkal akar; hindari semprotan air keras ke tanah agar spora tidak memercik (rain splash).",
                    "Aplikasikan fungisida hayati/protektif secara terarah pada rumpun yang bergejala.",
                    water_note,
                ],
                "impact": "Menghentikan perluasan bercak nekrotik sebelum merusak pucuk sehat.",
            },
            "campuran": {
                "title": "GEJALA AWAL INFEKSI GANDA (BRONTOK + BERCAK COKLAT) — SANITASI TERPADU",
                "rec": (
                    f"Terdeteksi gejala awal dua patogen sekaligus ({pathogen_detected}) sebesar {severity_final:.1f}% "
                    f"({sev_detail}) pada Umur {hst} Hari{weather_clause}. Kombinasi bintil putih bawah daun dan bercak "
                    "coklat memerlukan pemangkasan daun sakit sekaligus pengendalian kelembapan daun dan percikan tanah."
                ),
                "steps": [
                    "Petik dan musnahkan seluruh helai daun yang berbintil putih maupun berbercak coklat di luar bedeng.",
                    "Berikan perawatan fungisida/agen hayati merata pada bagian bawah dan atas daun sekitar titik infeksi.",
                    "Hentikan penyiraman dari atas kanopi di sore hari serta kurangi percikan air tanah.",
                    water_note,
                ],
                "impact": "Mengendalikan ko-infeksi Albugo dan Cercospora sebelum memasuki fase menyebar cepat.",
            },
        }
        chosen = specs.get(disease_key) or {
            "title": f"GEJALA AWAL TERDETEKSI ({pathogen_detected}) — RAWAT TERARAH",
            "rec": (
                f"Terdeteksi gejala awal {pathogen_detected} dengan kerusakan ringan ({sev_detail}) pada Umur {hst} Hari"
                f"{weather_clause}. Pangkas daun bergejala dan lakukan pengendalian terarah agar tidak meluas."
            ),
            "steps": [
                "Petik dan buang jauh dari kebun helai daun yang mulai menunjukkan gejala awal.",
                "Lakukan perawatan terarah sesuai patogen pada area tanaman yang bergejala.",
                "Jaga sirkulasi udara kebun dan hindari pembasahan daun di malam hari.",
                water_note,
            ],
            "impact": "Penanganan cepat melindungi mayoritas rumpun muda lainnya.",
        }
        return {
            "decision_code": "GEJALA AWAL",
            "decision_title": chosen["title"],
            "decision_level": "WARNING_EARLY",
            "severity_category": sev_cat,
            "recommendation": chosen["rec"],
            "action_steps": chosen["steps"],
            "economic_impact": chosen["impact"],
        }

    if stage_mode == "young_spread":
        specs = {
            "brontok": {
                "title": "PENYEBARAN BRONTOK AKTIF PADA TANAMAN MUDA — CABUT RUMPUN BERGEJALA!",
                "rec": (
                    f"Serangan Karat Putih/Brontok (Albugo) telah mencapai {severity_final:.1f}% ({sev_detail}) pada Umur {hst} Hari"
                    f"{weather_clause}. Pada tingkat keparahan >5% di fase muda, banyak pustula putih sudah siap pecah dan "
                    "melepaskan spora melalui angin/air ke seluruh petak, sehingga pencabutan rumpun parah (roguing) wajib segera dilakukan."
                ),
                "steps": [
                    "Segera cabut rumpun yang berbintil putih parah ke wadah tertutup dan musnahkan di luar kebun.",
                    "Lindungi rumpun sehat di radius sekitarnya dengan agen hayati/fungisida terarah pada bawah daun.",
                    "Perbaiki sirkulasi udara kanopi serta hentikan penyiraman sore/malam hari.",
                    water_note,
                ],
                "impact": "Mencegah wabah spora Albugo menyebar ke seluruh bedeng tanaman muda.",
            },
            "klorosis": {
                "title": "KLOROSIS MELUAS PADA TANAMAN MUDA — KOREKSI HARA, DRAINASE & SELEKSI",
                "rec": (
                    f"Luas penguningan daun (Klorosis) mencapai {severity_final:.1f}% ({sev_detail}) pada Umur {hst} Hari"
                    f"{soil_clause}. Karena tidak ditemukan pustula spora putih maupun nekrosis coklat, peluasan warna kuning "
                    "lebih mengarah pada defisiensi Nitrogen/Zat Besi berat atau gangguan akar (tergenang/kekeringan), "
                    "kecuali pada rumpun yang kerdil/keriting kaku (indikasi virus)."
                ),
                "steps": [
                    "Evaluasi drainase bedeng dan kadar air akar 3–5 cm (kuras bila menggenang, atau siram bila tanah kering <35%).",
                    "Berikan pemupukan susulan Nitrogen/hara mikro seimbang untuk mendorong tunas daun baru yang hijau.",
                    "Cabut secara selektif HANYA rumpun yang tampak kerdil berat/daun mengeriting tidak pulih.",
                    water_note,
                ],
                "impact": "Memulihkan petak muda secara agronomis tanpa pencabutan massal atau semprot kimia keliru.",
            },
            "bercak_coklat": {
                "title": "BERCAK COKLAT MELUAS (CERCOSPORA) — PANGKAS BERAT & ISOLASI AREA!",
                "rec": (
                    f"Kerusakan Bercak Coklat / Cercospora telah mencapai {severity_final:.1f}% ({sev_detail}) pada Umur {hst} Hari"
                    f"{weather_clause}. Cendawan nekrotrofik dapat menjalar ke tangkai serta merontokkan daun muda apabila "
                    "serasah terinfeksi dibiarkan di tanah yang lembap, sehingga rumpun berbercak berat harus diisolasi."
                ),
                "steps": [
                    "Cabut atau pangkas berat rumpun yang membusuk/berbercak coklat parah dan buang jauh dari lahan.",
                    "Bersihkan seluruh sisa daun gugur di atas tanah agar tidak menjadi sumber spora Cercospora.",
                    "Semprotkan fungisida protektif/hayati pada rumpun sehat sekitar dan pastikan bedeng tidak tergenang.",
                    water_note,
                ],
                "impact": "Memutus sumber inokulum tanah sehingga tanaman muda di sekitarnya tetap tumbuh sehat.",
            },
            "campuran": {
                "title": "INFEKSI GANDA MELUAS (BRONTOK + BERCAK COKLAT) — ISOLASI SEGERA!",
                "rec": (
                    f"Serangan gabungan Albugo dan Cercospora telah mencapai {severity_final:.1f}% ({sev_detail}) pada Umur {hst} Hari"
                    f"{weather_clause}. Tekanan dua patogen bersamaan mempercepat kerusakan daun dan batang muda, sehingga "
                    "rumpun sakit parah perlu segera diisolasi sebelum menulari satu bedengan."
                ),
                "steps": [
                    "Cabut rumpun yang terserang berat (berbintil putih maupun berbercak coklat) dan musnahkan di luar kebun.",
                    "Berikan perlindungan fungisida/agen hayati merata (bawah & atas daun) pada tanaman sehat di sekitarnya.",
                    "Pastikan drainase lancar dan siram hanya di area pangkal akar.",
                    water_note,
                ],
                "impact": "Menyelamatkan petak sehat dari kegagalan panen dini akibat infeksi ganda.",
            },
        }
        chosen = specs.get(disease_key) or {
            "title": f"PENYAKIT MENYEBAR ({pathogen_detected}) — ISOLASI RUMPUN SAKIT!",
            "rec": (
                f"Kerusakan daun mencapai {severity_final:.1f}% ({sev_detail}) pada tanaman muda Umur {hst} Hari{weather_clause}. "
                "Isolasi rumpun yang terinfeksi berat untuk mencegah penularan ke tanaman sehat di sekitarnya."
            ),
            "steps": [
                "Segera cabut tanaman/rumpun dengan kerusakan terparah dan musnahkan di luar kebun.",
                "Lindungi rumpun sehat di sekitarnya dan hentikan penyiraman daun dari atas.",
                "Kurangi kelembapan berlebih dan pastikan air tidak menggenang.",
                water_note,
            ],
            "impact": "Mencegah penularan menyeluruh ke petak tanaman muda.",
        }
        return {
            "decision_code": "ISOLASI TANAMAN",
            "decision_title": chosen["title"],
            "decision_level": "DANGER_ROGUING",
            "severity_category": sev_cat,
            "recommendation": chosen["rec"],
            "action_steps": chosen["steps"],
            "economic_impact": chosen["impact"],
        }

    if stage_mode == "harvest_early":
        specs = {
            "brontok": {
                "title": "BRONTOK RINGAN DI USIA PANEN — SORTIR BINTIL & JANGAN SEMPROT KIMIA!",
                "rec": (
                    f"Terdeteksi gejala ringan Karat Putih/Brontok ({sev_detail}) pada tanaman Usia Panen Umur {hst} Hari"
                    f"{weather_clause}. Karena waktu panen sangat dekat, pestisida kimia DILARANG demi mencegah residu; "
                    "petik daun berbintil agar spora tidak pecah saat kelembapan meningkat dan majukan panen bila cuaca lembap-panas."
                ),
                "steps": [
                    f"Dilarang menyemprot pestisida kimia karena tanaman berumur {hst} Hari (menjaga sayur bebas residu).",
                    "Petik dan pisahkan helai daun yang mulai berbintil putih kapur.",
                    "Apabila terjadi kondisi lembap tinggi atau habis hujan langsung panas, majukan panen ke esok pagi.",
                    water_note,
                ],
                "impact": "Menjaga keamanan pangan bebas residu sekaligus mencegah bintil Brontok melebar sebelum panen.",
            },
            "klorosis": {
                "title": "KLOROSIS RINGAN DI USIA PANEN — SORTIR DAUN TUA TANPA KIMIA",
                "rec": (
                    f"Terdeteksi penguningan ringan sebesar {severity_final:.1f}% ({sev_detail}) pada tanaman Siap Panen "
                    f"(Umur {hst} Hari){soil_clause}. Kondisi ini merupakan penuaan daun bawah atau penurunan serapan Nitrogen "
                    "menjelang panen (bukan serangan spora aktif), sehingga cukup disortir saat ikat tanpa bahan kimia."
                ),
                "steps": [
                    f"Tidak perlu menyemprot pestisida maupun pupuk daun kimia karena sudah Usia Panen ({hst} Hari).",
                    "Jaga kelembapan tanah akar secukupnya agar daun tetap segar dan berbobot saat dipetik.",
                    "Pisahkan helai daun bawah yang menguning saat mengikat hasil panen agar tampilan ikatan hijau merata.",
                    water_note,
                ],
                "impact": "Mempertahankan kesegaran warna ikatan panen & 100% bebas residu kimia.",
            },
            "bercak_coklat": {
                "title": "BERCAK COKLAT RINGAN DI USIA PANEN — SANITASI DAUN TANPA FUNGISIDA KIMIA",
                "rec": (
                    f"Terdeteksi bercak coklat ringan sebesar {severity_final:.1f}% ({sev_detail}) pada Usia Panen (Umur {hst} Hari)"
                    f"{weather_clause}. Bercak nekrotik dapat melebar ke pucuk bila terkena hujan atau percikan tanah; karena "
                    "penyemprotan fungisida kimia dilarang menjelang panen, pangkas daun berbercak dan hindari siram keras."
                ),
                "steps": [
                    f"Dilarang menyemprot fungisida/pestisida kimia karena umur sudah {hst} Hari (batas aman panen).",
                    "Buang helai daun yang memiliki bercak coklat agar tidak meluas atau membusuk di ikatan panen.",
                    "Siram hanya di pangkal akar dan percepat panen bila hujan deras berpotensi memicu percikan tanah.",
                    water_note,
                ],
                "impact": "Melindungi mutu visual pucuk daun siap panen tanpa residu fungisida.",
            },
            "campuran": {
                "title": "GEJALA RINGAN INFEKSI GANDA DI USIA PANEN — SORTIR KETAT TANPA KIMIA",
                "rec": (
                    f"Terdeteksi gejala ringan dua patogen ({pathogen_detected}) sebesar {severity_final:.1f}% ({sev_detail}) "
                    f"pada Usia Panen (Umur {hst} Hari){weather_clause}. Penyemprotan kimia dilarang dekat waktu panen, "
                    "sehingga perlu pembuangan selektif daun berbintil maupun berbercak coklat dan kesiapan panen cepat."
                ),
                "steps": [
                    f"Dilarang menyemprot pestisida kimia pada umur {hst} Hari.",
                    "Petik dan singkirkan daun dengan bintil putih maupun bercak coklat ringan.",
                    "Siapkan panen lebih awal dalam 1–2 hari bila kelembapan kebun tetap tinggi.",
                    water_note,
                ],
                "impact": "Menjaga keamanan konsumsi & mencegah dua gejala ringan meluas sebelum panen.",
            },
        }
        chosen = specs.get(disease_key) or {
            "title": "GEJALA RINGAN DI USIA PANEN — JANGAN SEMPROT KIMIA!",
            "rec": (
                f"Tanaman berumur {hst} Hari (Usia Panen) menunjukkan gejala ringan {pathogen_detected} "
                f"({severity_final:.1f}%){weather_clause}. DILARANG menyemprot pestisida kimia menjelang panen!"
            ),
            "steps": [
                f"Jangan menyemprot pestisida kimia karena tanaman berumur {hst} Hari (mencegah residu racun).",
                "Buang helai daun yang menunjukkan gejala ringan sebelum pengikatan.",
                "Percepat jadwal panen apabila kondisi cuaca berisiko memperburuk gejala.",
                water_note,
            ],
            "impact": "Sayur tetap aman dikonsumsi dan nilai jual terjaga.",
        }
        return {
            "decision_code": "SIAP PANEN",
            "decision_title": chosen["title"],
            "decision_level": "WARNING_EARLY",
            "severity_category": sev_cat,
            "recommendation": chosen["rec"],
            "action_steps": chosen["steps"],
            "economic_impact": chosen["impact"],
        }

    # stage_mode == "harvest_danger" (PANEN DINI — adapted specifically per disease!)
    specs = {
        "brontok": {
            "title": "PERINGATAN BRONTOK USIA PANEN: LAKUKAN PANEN DINI SEKARANG!",
            "rec": (
                f"Infeksi Karat Putih/Brontok (Albugo) pada kangkung Usia Panen (Umur {hst} Hari) telah mencapai "
                f"{severity_final:.1f}% ({sev_detail}){weather_clause}. Pustula spora putih pada permukaan bawah daun "
                "mudah pecah dan menulari rumpun sekitarnya dalam waktu singkat sehingga ikatan rentan ditolak pasar "
                "akibat bercak kapur. Karena penyemprotan kimia dilarang di masa panen, PANEN DINI SEKARANG menjadi "
                "keputusan terbaik untuk menyelamatkan daun sehat yang masih bernilai jual tanpa residu pestisida."
            ),
            "steps": [
                f"Segera lakukan PANEN DINI hari ini pada petak bergejala (Umur {hst} Hari) sebelum bintil Brontok menyebar lebih luas.",
                "Jangan menyemprot pestisida kimia — tidak dapat menghapus bintil yang sudah terbentuk dan meninggalkan residu berbahaya.",
                "Saat mengikat hasil panen, sortir ketat dan pisahkan helai daun berbintil putih kapur agar ikatan tetap diterima pasar.",
                "Setelah panen, bersihkan sisa tanaman dan jemur bedeng untuk mematikan spora Albugo sebelum tanam ulang.",
            ],
            "impact": "Menyelamatkan hasil panen bernilai jual dari wabah Brontok & menjaga sayur bebas residu.",
        },
        "klorosis": {
            "title": "KLOROSIS BERAT DI USIA PANEN: SEGERA PANEN SEBELUM LAYU & SUSUT BOBOT!",
            "rec": (
                f"Penguningan daun (Klorosis) telah mencapai {severity_final:.1f}% ({sev_detail}) pada tanaman Usia Panen "
                f"(Umur {hst} Hari){soil_clause}. Kerusakan setinggi ini pada umur panen bukan disebabkan ledakan spora jamur, "
                "melainkan degradasi klorofil akibat kekurangan Nitrogen/hara atau stres akar air dan panas. Menunda panen "
                "atau menyemprot pestisida di umur >=16 Hari tidak akan mengembalikan warna hijau daun secara ekonomis, "
                "sehingga PANEN SEGERA (PANEN DINI) diperlukan sebelum daun menguning berubah layu/rontok."
            ),
            "steps": [
                f"Segera panen petak kangkung (Umur {hst} Hari) sebelum daun yang menguning layu/mengering dan menurunkan bobot segar.",
                "Jangan menyemprot pestisida atau fungisida karena penyebab terdeteksi adalah klorosis, bukan infeksi spora jamur.",
                "Saat pengikatan, pisahkan helai daun tua yang menguning penuh agar tampilan ikatan tetap hijau segar dan seragam.",
                "Evaluasi pemupukan Nitrogen dasar serta kestabilan air zona akar atas (3–5 cm) sebelum kloter tanam berikutnya.",
            ],
            "impact": "Menyelamatkan bobot segar & mutu visual panen tanpa pemborosan pestisida kimia.",
        },
        "bercak_coklat": {
            "title": "BERCAK COKLAT MELUAS DI USIA PANEN: LAKUKAN PANEN DINI & SORTIR PUCUK!",
            "rec": (
                f"Kerusakan Bercak Coklat / Cercospora telah mencapai {severity_final:.1f}% ({sev_detail}) pada kangkung Usia Panen "
                f"(Umur {hst} Hari){weather_clause}. Jaringan daun yang sudah mengalami nekrosis coklat tidak dapat pulih hijau "
                "kembali dan berisiko membusuk atau merembet ke daun muda bila terkena kelembapan/percikan tanah. Karena fungisida "
                "kimia dilarang pada umur >=16 Hari, PANEN DINI SEKARANG paling tepat untuk menyelamatkan pucuk dan batang sehat."
            ),
            "steps": [
                f"Segera lakukan PANEN DINI hari ini untuk memanen batang dan pucuk sehat sebelum nekrosis coklat meluas.",
                f"Dilarang menyemprot fungisida kimia pada Umur {hst} Hari demi menjaga sayuran aman bebas residu.",
                "Pangkas dan pisahkan seluruh daun yang berbercak coklat/mengering saat menyortir ikatan; hindari menyiram daun sebelum panen.",
                "Setelah panen selesai, bersihkan serasah daun coklat dari permukaan tanah serta perbaiki drainase bedeng untuk memutus inokulum Cercospora.",
            ],
            "impact": "Mencegah perluasan bercak nekrotik/busuk ke pucuk sehat & mempertahankan hasil panen tanpa residu kimia.",
        },
        "campuran": {
            "title": "INFEKSI GANDA DI USIA PANEN: LAKUKAN PANEN DINI & SORTIR KETAT SEKARANG!",
            "rec": (
                f"Terdeteksi infeksi ganda aktif ({pathogen_detected}) dengan kerusakan {severity_final:.1f}% ({sev_detail}) "
                f"pada kangkung Usia Panen (Umur {hst} Hari){weather_clause}. Gabungan pecahnya pustula putih (Albugo) di bawah "
                "daun dan nekrosis jaringan coklat (Cercospora) menurunkan mutu daun secara cepat dari dua jalur penularan. "
                "Dengan larangan penyemprotan kimia menjelang panen, PANEN DINI dan sortir ketat adalah langkah paling aman."
            ),
            "steps": [
                f"Segera lakukan PANEN DINI hari ini pada petak bergejala (Umur {hst} Hari) sebelum kerusakan merata ke pucuk sehat.",
                "Dilarang menyemprot pestisida atau fungisida kimia pada umur panen untuk menghindari residu berbahaya.",
                "Sortir ketat saat pengikatan: pisahkan helai daun yang berbintil putih maupun berbercak coklat dari ikatan layak jual.",
                "Bersihkan total sisa tanaman dan lakukan penjemuran/sanitasi bedeng sebelum tanam ulang untuk memutus spora ganda.",
            ],
            "impact": "Membatasi kerugian akibat ko-infeksi Albugo + Cercospora & menjaga hasil jual bebas residu.",
        },
    }
    chosen = specs.get(disease_key) or {
        "title": "PERINGATAN PANEN: LAKUKAN PANEN DINI SEKARANG!",
        "rec": (
            f"Terdeteksi {pathogen_detected} dengan kerusakan {severity_final:.1f}% ({sev_detail}) pada Umur {hst} Hari "
            f"(Usia Panen){weather_clause}. Penundaan panen berisiko memperluas kerusakan mutu daun, sementara pestisida "
            "kimia dilarang menjelang panen; lakukan PANEN DINI untuk menyelamatkan rumpun yang masih sehat."
        ),
        "steps": [
            f"Segera lakukan PANEN DINI hari ini pada petak bergejala (Umur {hst} Hari).",
            "Jangan menyemprot pestisida kimia karena usia panen rentan meninggalkan residu.",
            "Pisahkan helai daun yang rusak/berbercak saat mengikat hasil panen.",
            "Bersihkan dan jemur lahan setelah panen sebelum memulai kloter berikutnya.",
        ],
        "impact": "Menyelamatkan hasil panen bernilai jual & bebas biaya/residu pestisida.",
    }
    return {
        "decision_code": "PANEN DINI",
        "decision_title": chosen["title"],
        "decision_level": "DANGER_HARVEST",
        "severity_category": sev_cat,
        "recommendation": chosen["rec"],
        "action_steps": chosen["steps"],
        "economic_impact": chosen["impact"],
    }


def _select_multimodal_decision(
    severity_top: float,
    severity_bottom: float,
    severity_final: float,
    pathogen_detected: str,
    hst: int,
    variety: str,
    temperature: float,
    humidity: float,
    soil_moisture: float,
    post_rain_heat_spike: bool,
    phase_info: Dict[str, Any],
    sev_cat: str,
    topsoil_dry: bool,
    top_disease_key: Optional[str] = None,
    bottom_disease_key: Optional[str] = None,
) -> Dict[str, Any]:

    # CASE A: No pathogen lesions detected on either leaf surface (Severity == 0%)
    if severity_final <= 0.0:
        # Condition 3: Disambiguasi Stres Air / Layu Kurang Air (Lembab Tanah < 35%)
        if topsoil_dry:
            return {
                "decision_code": "KURANG AIR",
                "decision_title": "LAYU KARENA TANAH KERING — BUKAN PENYAKIT!",
                "decision_level": "WARNING_WATER",
                "severity_category": sev_cat,
                "recommendation": (
                    "Bagian atas dan bawah daun bersih dari bintil maupun bercak penyakit (Kerusakan 0%), "
                    f"tetapi Lembab Tanah sangat kering ({soil_moisture:.0f}%). Tanaman layu karena akar bagian atas "
                    "kekurangan air. JANGAN SEMPROT PESTISIDA! Segera siram dengan air bersih."
                ),
                "action_steps": [
                    "Jangan menyemprotkan pestisida kimia (seperti Curacron/Antracol) karena tanaman tidak sakit.",
                    f"Segera siram air hingga Lembab Tanah kembali ideal ({phase_info['target_soil_moisture']}).",
                    "Jika matahari sedang terik (>31°C), siram perlahan di area akar/tanah.",
                    f"Ikuti jadwal siram {phase_info['phase_short']} (Umur {hst} Hari): {phase_info['watering_freq']}.",
                ],
                "economic_impact": "Hemat biaya pestisida 100% (Mencegah salah semprot obat kimia).",
            }

        # Condition 2: Peringatan Dini Cuaca Pemicu Brontok (Post-Rain Heat Spike)
        if post_rain_heat_spike:
            return {
                "decision_code": "WASPADA CUACA",
                "decision_title": "DAUN MASIH SEHAT, NAMUN CUACA RAWAN PENYAKIT BRONTOK",
                "decision_level": "INFO_WEATHER",
                "severity_category": sev_cat,
                "recommendation": (
                    "Saat ini daun masih sehat (Kerusakan 0%), tetapi sensor mendeteksi cuaca "
                    f"'Habis Hujan/Lembab Langsung Panas' (Suhu {temperature:.1f}°C). "
                    "Kondisi uap lembab-panas ini dapat memicu munculnya bintil putih Brontok dalam <24 jam."
                ),
                "action_steps": [
                    "Jangan menyiram daun pada sore atau malam hari (di atas pukul 16.30) agar daun tidak basah semalaman.",
                    "Pastikan aliran udara di sekitar petak kangkung lancar.",
                    "Periksa kembali bagian bawah daun besok pagi untuk memantau ada tidaknya bintil putih.",
                    "Belum perlu menyemprotkan obat/fungisida karena daun masih sehat.",
                ],
                "economic_impact": "Pencegahan dini sebelum jamur menyerang tanaman.",
            }

        # Condition 1: Kondisi Aman (Healthy + Normal Microclimate)
        return {
            "decision_code": "SEHAT",
            "decision_title": "TANAMAN SEHAT & KONDISI KEBUN IDEAL",
            "decision_level": "SAFE",
            "severity_category": sev_cat,
            "recommendation": (
                f"Tanaman {variety} (Umur {hst} Hari) dalam kondisi sehat. "
                f"Permukaan atas dan bawah daun bersih dari penyakit (0%), serta Lembab Tanah cukup ({soil_moisture:.0f}%)."
            ),
            "action_steps": [
                f"Lanjutkan penyiraman rutin untuk {phase_info['phase_name']}: {phase_info['watering_freq']}.",
                f"Pertahankan Lembab Tanah pada kisaran {phase_info['target_soil_moisture']}.",
                "Tidak diperlukan penyemprotan obat maupun pestisida.",
            ],
            "economic_impact": "Pertumbuhan optimal dan bebas biaya pestisida.",
        }

    # CASE B: Pathogen lesions / leaf damage detected (Severity > 0%)
    disease_key = _resolve_primary_disease_key(
        pathogen_detected, top_disease_key, bottom_disease_key
    )
    weather_clause, soil_clause = _build_sensor_risk_clauses(
        temperature=temperature,
        humidity=humidity,
        soil_moisture=soil_moisture,
        post_rain_heat_spike=post_rain_heat_spike,
        topsoil_dry=topsoil_dry,
    )
    water_note = (
        f"Catatan Air: Lembab Tanah terdeteksi kering ({soil_moisture:.0f}%). Siram perlahan area akar tanpa membasahi daun."
        if topsoil_dry
        else f"Kondisi Air: Lembab Tanah terpantau {soil_moisture:.0f}% (hindari menyiram kanopi agar daun tetap kering)."
    )

    if hst < 16:
        stage_mode = "young_early" if severity_final <= 5.0 else "young_spread"
    else:
        stage_mode = "harvest_early" if severity_final <= 5.0 else "harvest_danger"

    return _build_disease_specific_decision(
        stage_mode=stage_mode,
        disease_key=disease_key,
        severity_top=severity_top,
        severity_bottom=severity_bottom,
        severity_final=severity_final,
        pathogen_detected=pathogen_detected,
        hst=hst,
        sev_cat=sev_cat,
        water_note=water_note,
        weather_clause=weather_clause,
        soil_clause=soil_clause,
    )


def evaluate_multimodal_decision(
    severity_top: float,
    severity_bottom: float,
    severity_final: float,
    pathogen_detected: str,
    hst: int,
    variety: str,
    temperature: float,
    humidity: float,
    soil_moisture: float,
    post_rain_heat_spike: bool,
    top_disease_key: Optional[str] = None,
    bottom_disease_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the 7-Condition Multimodal Decision Matrix combining:
    - Dual-Surface AI Severity (Top + Bottom) & Disease-Specific Handling
    - Lembab Tanah (3-5 cm depth)
    - Canopy Microclimate & Post-Rain Heat Spike
    - Plant Age in Days (Umur Hari)
    Plus pathogen etiology & extreme-weather trigger explanation for the 3 diseases.
    """
    hst = max(1, int(hst))
    phase_info = get_hst_phase_info(hst)
    sev_cat = categorize_severity(severity_final)
    topsoil_dry = soil_moisture < 35.0

    result = _select_multimodal_decision(
        severity_top=severity_top,
        severity_bottom=severity_bottom,
        severity_final=severity_final,
        pathogen_detected=pathogen_detected,
        hst=hst,
        variety=variety,
        temperature=temperature,
        humidity=humidity,
        soil_moisture=soil_moisture,
        post_rain_heat_spike=post_rain_heat_spike,
        phase_info=phase_info,
        sev_cat=sev_cat,
        topsoil_dry=topsoil_dry,
        top_disease_key=top_disease_key,
        bottom_disease_key=bottom_disease_key,
    )
    cause_target = pathogen_detected if severity_final > 0.0 else "Tidak Ada Penyakit (Daun Sehat)"
    result["disease_cause"] = get_disease_cause_info(
        pathogen_detected=cause_target,
        temperature=temperature,
        humidity=humidity,
        soil_moisture=soil_moisture,
        post_rain_heat_spike=post_rain_heat_spike,
        top_disease_key=top_disease_key if severity_final > 0.0 else "sehat",
        bottom_disease_key=bottom_disease_key if severity_final > 0.0 else "sehat",
    )
    return result
