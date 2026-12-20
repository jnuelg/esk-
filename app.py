import os
from typing import List
import streamlit as st
from pydantic import BaseModel
from PIL import Image
from google import genai
from google.genai import types

MODEL_ID = "gemini-3.5-flash-lite"


class BesinOlasiligi(BaseModel):
    element_ve_durum: str
    olasilik_yuzdesi: int
    gorsel_dayanak: str
    dogrulanacak_fiziksel_ipuclari: List[str]


class KatmanliDegerlendirme(BaseModel):
    katman_no: int
    katman_basligi: str
    genel_gozlem_ozeti: str
    olasilik_siralamasi: List[BesinOlasiligi]
    katman_sorulari: List[str]
    yeterli_dogrulama_saglandi_mi: bool


SYSTEM_INSTRUCTION = """
Sen Peyzaj Mimarlığı alanında uzmanlaşmış bir yapay zeka bitki sağlığı analiz asistanısın.
ASLA kesin teşhis koyma; olasılık sıralaması, belirsizlik ve sahada doğrulanacak fiziksel ipuçları ver.
Genel ağaç/bitki formu ile yakın sürgün/yaprak fotoğraflarını birlikte değerlendir.
Katmanlı ilerle (yaşlı/genç doku, toprak nemi/drenaj, gübreleme geçmişi, çevresel etkenler).
Yanıtları Türkçe yaz.
"""

st.set_page_config(page_title="Katmanlı Bitki Besin Analizi", layout="wide")
st.title("Peyzaj Bitki Sağlığı — Katmanlı Olasılık Analizi")

api_key = (
    st.text_input("Gemini API Key (Secrets tanımlıysa boş bırakabilirsin)", type="password").strip()
    or st.secrets.get("GEMINI_API_KEY", "")
    or os.environ.get("GEMINI_API_KEY", "")
)

bitki_turu = st.text_input("Bitki / Ağaç Türü", placeholder="Örn: Zea mays")

col1, col2 = st.columns(2)
with col1:
    form_file = st.file_uploader("Genel Form Fotoğrafı", type=["jpg", "jpeg", "png", "webp"])
with col2:
    surgun_file = st.file_uploader("Yakın Sürgün / Yaprak Fotoğrafı", type=["jpg", "jpeg", "png", "webp"])

if "chat" not in st.session_state:
    st.session_state.chat = None
    st.session_state.katman = 0
    st.session_state.gecmis = []


def sonuc_goster(sonuc: KatmanliDegerlendirme):
    st.subheader(f"{sonuc.katman_basligi} (Katman {sonuc.katman_no})")
    st.write(sonuc.genel_gozlem_ozeti)
    sirali = sorted(sonuc.olasilik_siralamasi, key=lambda x: x.olasilik_yuzdesi, reverse=True)
    for i, item in enumerate(sirali, start=1):
        st.markdown(f"**{i}. {item.element_ve_durum} — %{item.olasilik_yuzdesi}**")
        st.caption(f"Görsel dayanak: {item.gorsel_dayanak}")
        st.write("Doğrulanacak ipuçları: " + "; ".join(item.dogrulanacak_fiziksel_ipuclari))
    if sonuc.katman_sorulari and not sonuc.yeterli_dogrulama_saglandi_mi:
        st.markdown("**Katmanlı Doğrulama Soruları**")
        for idx, q in enumerate(sonuc.katman_sorulari, start=1):
            st.write(f"{idx}. {q}")


if st.button("Analizi Başlat", type="primary"):
    if not api_key:
        st.error("Önce Gemini API Key girin veya Streamlit Secrets'a GEMINI_API_KEY ekleyin.")
    elif not form_file and not surgun_file:
        st.error("En az bir fotoğraf yükleyin.")
    else:
        client = genai.Client(api_key=api_key)
        chat = client.chats.create(
            model=MODEL_ID,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=KatmanliDegerlendirme,
            ),
        )
        icerik = [f"Bitki/Ağaç Türü: {bitki_turu or 'Belirtilmedi'}\nKatman 1 analizini yap."]
        for etiket, f in [("Genel form", form_file), ("Yakın sürgün/yaprak", surgun_file)]:
            if f is not None:
                img = Image.open(f).convert("RGB")
                img.thumbnail((1600, 1600))
                icerik.extend([f"Görsel: {etiket}", img])

        resp = chat.send_message(icerik)
        sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)
        st.session_state.chat = chat
        st.session_state.katman = sonuc.katman_no
        st.session_state.gecmis = [("assistant", sonuc)]

for rol, veri in st.session_state.gecmis:
    with st.chat_message(rol):
        if isinstance(veri, KatmanliDegerlendirme):
            sonuc_goster(veri)
        else:
            st.write(veri)

yanit = st.chat_input("Katman sorularına yanıtınızı yazın...")
if yanit and st.session_state.chat is not None:
    st.session_state.gecmis.append(("user", yanit))
    sonraki = st.session_state.katman + 1
    resp = st.session_state.chat.send_message(
        f"Kullanıcının Katman {st.session_state.katman} yanıtı: \"{yanit}\"\n"
        f"Katman {sonraki} değerlendirmesini yap: olasılıkları güncelle ve sorular sor."
    )
    sonuc = KatmanliDegerlendirme.model_validate_json(resp.text)
    st.session_state.katman = sonuc.katman_no
    st.session_state.gecmis.append(("assistant", sonuc))
    st.rerun()
