# Deney Defteri: plane-rl

Bu dosyada her eğitimin (run) neyi denediği, sonucu ve ondan ne öğrendiğimiz yazıyor. Ayarlar Mac'teki
`runs/<isim>/config.yaml` dosyalarından alındı. Rakamlar, senin terminalde ölçüp attığın sonuçlardan geliyor.
Bilmediğimiz bir rakamı tahmin etmek yerine **?** ile işaretledim.

Kısaltmalar: **w** = rüzgar (m/s), **g** = gust (ani rüzgar), **sink** = yere değerken düşüş hızı (m/s, düşük olan daha iyi),
**AP** = klasik otopilot. Aksi yazmıyorsa her test 100 episode ile yapıldı.

## Soy ağacı (hangi model hangisinden türedi)

```
s1_cruise -> s1_wind -> s2_circuit -> s3_land -> s3_land_wind -> s4_takeoff -> s5_mission
                                        |                           |
                                        +-> targon_deneme_1         +-> targon_yeni -> targon_yeni_2
                                            (w_cross 0.2)                    |
                                                                             +-> targon_w6 -> targon_flare2 -> targon_land2  <- EN İYİ MODEL
```

## En iyi model: `targon_land2`

| Rüzgar | targon_land2 | Otopilot |
|---|---|---|
| w4 g0.8 (500 ep) | **%100** | %85 (100 ep, targon_yeni testinden) |
| w6 g1.2 | **%100** | %51 |
| w8 g1.4 (500 ep, eğitimde hiç görmedi) | **%98** (4 sert iniş, 4 overshoot, sink 0.45) | %30 |

Aynı w8 testinde (500 ep) bir önceki model `targon_w6` %95 aldı: 15 sert iniş, 5 overshoot. Yani toplam hata 25'ten 10'a indi.

---

## Run'lar, sırayla

### 1. `s1_cruise`: dengeli uçuş
- **Ayar:** task cruise, w0 g0, 300k adım, sıfırdan (init yok)
- **Amaç:** Düz bir çizgide irtifa, yön ve hızı tutmak.
- **Sonuç:** M1 bitti. Sayısal evaluate sonucu kaydedilmedi (?).
- **Öğrendiğimiz:** `w_smooth`, kumandayı sert oynatmayı cezalandırıyor. Ceza olmasa ajan çubuğu titretebilirdi.

### 2. `s1_wind`: rüzgarda dengeli uçuş
- **Ayar:** task cruise, w4 g0.8, init s1_cruise, 300k
- **Sonuç:** ?
- **Öğrendiğimiz:** Bu run'ı ilk seferde atlamıştık, s2 de "model.zip yok" hatası vermişti. Zincirde bir halkayı atlayamazsın, çünkü her aşama bir öncekinin modelinden başlıyor.

### 3. `s2_circuit`: rota takibi
- **Ayar:** task circuit, w4 g0.8, init s1_wind, 1M
- **Sonuç:** RL %100 başarı, %0 crash. AP de %100. RL'in ödülü yaklaşık 3 puan daha yüksek.
- **Öğrendiğimiz:** Görev otopilot için fazla kolay, ikisi berabere. Daha yüksek ödül, daha iyi pilot demek değil.

### 4. `s3_land`: iniş (sakin hava)
- **Ayar:** task land, w0 g0, init s2_circuit, 1M
- **Sonuç:** RL %100, sink **0.26**. AP %100, sink 0.90. RL 3.5 kat daha yumuşak indi.
- **Öğrendiğimiz:** RL'in klasik yöntemi geçtiği ilk yer iniş oldu.
- **Yan sorun:** Uçak çizgiyi "estetik" takip etmiyordu. Çünkü çizgiden sapma cezası (`w_cross` 0.05) küçüktü ve ajan sadece inişe odaklanmıştı. Ajan sadece ödülde yazanı yapar.

### 5. `targon_deneme_1`: çizgiye sıkı bağlı kalma deneyi (`configs/tight_line.yaml`)
- **Ayar:** task land, w0 g0, **w_cross 0.2** (4 kat), init s3_land, 1M
- **Sonuç:** Başarı %100'den **%66'ya düştü**. Hataların %34'ü "overshot: never touched down".
- **Gözlem:** Mission'da izleyince kötü göründü. Bunun sebebi land'de eğitilip mission'da izlenmesiydi (görev uyuşmazlığı). Land'de izleyince çizgiyi daha düzgün takip ediyordu.
- **Öğrendiğimiz:** Çizgiye kilitlenen ajan alçalmayı ihmal etti. Gözle "güzel" görünüyordu ama sayılar kötüydü, bu yüzden her zaman evaluate yap. **Bu deney düzelmedi.** Zincire s3_land ile devam ettik. Çizgi takibi daha sonra mission eğitimiyle iyileşti (bkz. targon_yeni_2).

### 6. `targon_deneme_2`
- **Ayar:** task circuit, w4 g0.8, init s1_wind, 1M
- **Sonuç:** Klasörde model.zip yok, yani eğitim bitmemiş ya da yarıda kalmış. Sonuç yok.

### 7. `s3_land_wind`: rüzgarda iniş
- **Ayar:** task land, w4 g0.8, init s3_land, 1M
- **Sonuç:** w4'te RL **%99**, sink 0.24; AP %79, sink 1.08. w6'da (hiç görmediği) RL **%94**, sink 0.28; AP %42, sink 1.32.
- **Öğrendiğimiz:** Genelleme. Hiç görmediği rüzgarda otopilot çöktü, RL dayandı.

### 8. `s4_takeoff`: kalkış
- **Ayar:** task takeoff, w4 g0.8, init s3_land_wind, 500k
- **Sonuç:** Kalkış %100. Ama `--task land` ile test edince iniş **%99'dan %33'e çöktü** (%65'i overshoot).
- **Öğrendiğimiz:** **Catastrophic forgetting.** Yeni görevi öğrenirken eskisini unuttu, çünkü aynı ağırlıklar iki zıt görevi öğreniyordu.

### 9. `s5_mission`: tam görev (forgetting çözümü)
- **Ayar:** task mission, w4 g0.8, init s4_takeoff, 2M
- **Sonuç:** İniş %33'ten **%98'e** geri geldi. Mission skoru: ?
- **Öğrendiğimiz:** Görevleri aynı eğitimde karışık göstermek forgetting'i çözüyor. Mission episode'larının %70'i rastgele bir bacaktan başlıyor.

### 10. `targon_yeni`: tam görev, temiz isimle
- **Ayar:** task mission, w4 g0.8, init s4_takeoff, 2M (s5_mission'ın aynısı, yeni isimle)
- **Sonuç:** Mission w4'te RL **%100**, sink 0.73; AP %85, sink 1.04. Land w4'te RL %98, sink 0.83; AP %79. Mission w6'da RL **%98** (1 crash, 1 sert iniş), sink 0.74; AP %51.
- **Sorun:** Ödül düşüktü (RL 72.9, AP 94.9). Base'den final'e dönüşte köşeyi geç dönüp S çiziyordu.
- **Öğrendiğimiz:** Başarı oranı ve sink, ödülden daha önemli. Düşük ödül uçağın "çirkin" uçtuğunu gösteriyordu.

### 11. `targon_yeni_2`: devam eğitimi
- **Ayar:** task mission, w4 g0.8, init targon_yeni, 2M
- **Sonuç:** %98, ödül 75.4. Final'deki S neredeyse kayboldu.
- **Öğrendiğimiz:** "Bitirmeyi" önce, "güzel bitirmeyi" sonra öğreniyor. Çizgi takibi sorunu burada iyileşti.

### 12. `targon_w6`: daha sert rüzgarda eğitim
- **Ayar:** task mission, **w6 g1.2**, init targon_yeni, 1M
- **Amaç:** targon_yeni'nin w6'daki 2 hatasını gidermek.
- **Sonuç:** w6'da hâlâ %98, kalan hatalar sert iniş. w8'de %94 (100 ep), 500 ep'te %95 (15 sert iniş, 5 overshoot).
- **Teşhis:** `--failures` ile seed'i bulup viewer'da izledin. Uçak süzülüş yolunu kusursuz takip ediyor ama yere kadar aynı açıyla iniyordu: **flare yok**.
- **Öğrendiğimiz:** Daha fazla rüzgarla eğitmek bunu düzeltmedi. Sorun eğitim süresinde değil, ödüldeydi.

### 13. `targon_flare`: yarım kaldı
- **Ayar:** `configs/ppo_flare.yaml` (w_flare 0.5), init targon_w6
- **Sonuç:** Model yok. Eğitim ilk denemede tamamlanmadı, `targon_flare2` adıyla yeniden koşuldu.

### 14. `targon_flare2`: flare ödülü
- **Ayar:** `configs/ppo_flare.yaml`: mission, w6 g1.2, **w_flare 0.5**, init targon_w6, 1M
- **Ne eklendi:** Son 5 metrede izin verilen düşüş hızı yüksekliğe göre azalıyor. Bundan hızlı düşmek her adımda ceza alıyor.
- **Sonuç (w8 g1.4):** RL **%73**, 0 sert iniş, sink 0.30, ama **25 overshoot**. AP %36. w6 sonucu: ?
- **Teşhis (seed 10003):** Uçak pistin 1 m üstünde pist boyunca süzülüp hiç teker koymadı.
- **Öğrendiğimiz:** **Reward hacking.** "Yumuşak in" dedik, ağ "hiç inme" yolunu buldu. Sorunu çözmedik, sadece başka bir yere taşıdık.

### 15. `targon_land2`: flare + süzülme cezası (EN İYİ)
- **Ayar:** `configs/ppo_flare_nofloat.yaml`: mission, w6 g1.2, w_flare 0.5, **w_float 0.05**, **bonus_early_touchdown 20**, init targon_flare2, 1M
- **Ne eklendi:** Hedef noktayı geçtikten sonra alçakta havada kalmak ceza alıyor. Hedefe yakın iyi iniş +20 bonus alıyor.
- **Sonuç:** w4 %100 (500 ep), w6 %100, w8 %98 (500 ep: 4 sert iniş, 4 overshoot, sink 0.45; AP %30).
- **Öğrendiğimiz:** Reward hacking'i bulup kapattık. Net kazanç targon_w6'ya göre en çok sert inişte: 15'ten 4'e. Farkı 100 değil 500 episode ile ölçtük, çünkü 100 episode'da 4 puanlık fark gürültü olabilirdi.

---

## Dürüst notlar
- Fizik basitleştirilmiş (6-DOF değil). "RL otopilottan iyi" sonucu **sadece bu sim ve bu basit P-kontrolcü otopilot** için geçerli.
- Her run tek bir seed (seed 0) ile eğitildi. Farklı bir seed ile sonuçlar biraz değişebilir.
- Bir sonraki gerçek adım ArduPilot SITL.

---

## Terminal komutları

### Her yeni terminal sekmesinde ilk iş
```bash
cd ~/Coding:Projects/AIML/UYGULAMA/plane-rl   # proje klasörüne gir
source ~/.venvs/rover/bin/activate            # Python ortamını aç. Satır başında (rover) görmelisin
```
Bunu yapmazsan "python not found" hatası alırsın.

### Kural: bir sekme = bir program
Viewer çalışan sekmeye yazdığın komutlar çalışmaz, sadece ekrana yazılır. **Cmd+T** ile yeni sekme aç.

### Test
```bash
pytest -q        # sim'in sağlam olduğunu kontrol eder (hepsi "passed" olmalı)
```

### Viewer (canlı izleme)
```bash
python src/viewer.py                # http://localhost:8001 açar: run, pilot, task, rüzgar, seed seçip izlersin
python src/viewer.py --port 8002    # 8001 doluysa başka portta açar
kill $(lsof -ti :8001)              # "Address already in use" derse 8001'de kalan eski viewer'ı kapatır
```
env.py değişince viewer'ı **Ctrl+C** ile kapatıp yeniden başlat. Yoksa eski kodla çalışır ("unknown env options" hatası).

### Eğitim (`train.py`)
```bash
python src/train.py --name s1_cruise --task cruise --steps 300000
#   --name    run'ın adı, runs/<isim>/ klasörüne kaydedilir (aynı isimle üstüne yazamazsın)
#   --task    cruise | circuit | land | takeoff | mission
#   --steps   kaç adım eğitilecek (--init ile: "bu kadar DAHA")

python src/train.py --name s1_wind --task cruise --wind 4 --gust 0.8 --init runs/s1_cruise --steps 300000
#   --wind / --gust   eğitimdeki rüzgar ve ani rüzgar
#   --init            sıfırdan değil, bu run'ın modelinden devam et (curriculum)

python src/train.py --name targon_land2 --config configs/ppo_flare_nofloat.yaml --init runs/targon_flare2 --steps 1000000
#   --config  ayar dosyası (ödül ağırlıkları dahil). Varsayılanı configs/ppo.yaml
```
Hazır config dosyaları:
- `configs/ppo.yaml`: varsayılan ayarlar
- `configs/tight_line.yaml`: w_cross 0.2 (targon_deneme_1)
- `configs/ppo_flare.yaml`: flare ödülü (targon_flare2)
- `configs/ppo_flare_nofloat.yaml`: flare + süzülme cezası (targon_land2)

Bir run "already exists" hatası verirse ya yeni bir `--name` seç ya da yarım kalan klasörü sil: `rm -rf runs/<isim>`

### Değerlendirme (`evaluate.py`)
```bash
python src/evaluate.py runs/targon_land2
#   RL, otopilot ve rastgele pilotu aynı 100 seed'de yan yana ölçer (run'ın kendi task/rüzgar ayarıyla)

python src/evaluate.py runs/targon_land2 --wind 8 --gust 1.4     # farklı (görülmemiş) rüzgarda test
python src/evaluate.py runs/s4_takeoff --task land               # başka görevde test (forgetting ölçmek için)
python src/evaluate.py runs/targon_land2 --episodes 500          # daha çok episode, gürültü azalır
python src/evaluate.py runs/targon_land2 --failures              # başarısız episode'ların seed'lerini listeler
python src/evaluate.py runs/targon_yeni --random-start           # mission'ı eğitimdeki gibi rastgele bacaktan başlatır
```
Çıktıdaki sütunlar: **success** (asıl metrik), **crash**, **reward** (ödül tanımı farklı olan run'lar arasında karşılaştırma),
**touchdown sink** (düşük = yumuşak iniş) ve hata türleri (hard landing, overshot, lost...).

### Başarısız bir episode'u izlemek
1. `python src/evaluate.py runs/<run> --wind 6 --gust 1.2 --failures` ile seed listesini al (RL başlığının altındakiler).
2. Viewer'da aynı run'ı, pilot RL, aynı task, aynı wind ve gust, mission start = runway seç, sonra o seed'i yaz.
3. Birebir aynı episode oynar. Üst ve yan görünüme bakıp nerede bozulduğunu bul.
