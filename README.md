# Plane RL: kalk, rotayı dön, geri in

Küçük bir sabit kanatlı İHA (2.5 kg köpük eğitim uçağı gibi) simülasyonda PPO ile uçmayı öğreniyor:
pistten kalkıyor, **önceden çizilmiş sabit bir rotayı** (havaalanı trafik paterni) dönüyor,
rüzgarda irtifa ve yönünü tutuyor, sonra aynı piste iniyor.

Rota sabit. Hedef yok, kamera yok, uçak hiçbir şeye tepki vermiyor; sadece çizgiyi takip ediyor.

```
          downwind  <-----------------------------
         |                                        ^
    base |                                        | crosswind
         v                                        |
          final --> [=== pist ===] --> upwind -----
                       ^ kalkış burada başlar
```

**Eğitimi sen yapacaksın.** Bu klasörde eğitilmiş model yok, "şu kadar başarı aldım" sonucu da yok.
Ben sadece simülasyonu, ödül fonksiyonunu, scriptleri yazdım ve kısa bir duman testiyle çalıştıklarını kontrol ettim
(o test modellerini sildim). Sayıları sen üreteceksin.

---

## Önce dürüstçe: bu ne, ne değil

- **Fizik basitleştirilmiş.** Tam 6 serbestlik dereceli bir uçuş modeli değil (atalet momentleri, kontrol yüzeyi
  aerodinamiği yok). "Yönelimi olan nokta kütle": kaldırma/sürükleme hücum açısına ve hıza bağlı, **stall var**,
  yatış açısı dönüş yaptırıyor (ve kaldırma kaybettiriyor), itki, yerçekimi, rüzgar + ani rüzgar (gust), pistte
  tekerlek sürtünmesi, kalkış ve teker koyma var. Bir laptop CPU'sunda saniyede binlerce adım koşsun diye böyle.
- **RL "pilotu" öğreniyor, servoyu değil.** Politika 3 şey söylüyor: istediğin hücum açısı, istediğin yatış,
  istediğin gaz. Bunları küçük bir gecikmeyle takip eden iç döngü hazır. Gerçek otopilotlar da böyle ikiye ayrılır
  (ArduPilot'ta bile iç döngü ayrı). Ham kanatçık/irtifa dümeni açılarından öğrenmek çok daha zor ve çok daha yavaş.
- **İniş zor.** Kalkış ve düz uçuş görece kolay. İniş, RL için bu projenin en zor kısmı: süzülüş açısını tutmak,
  yere yakın "flare" yapıp yumuşak koymak, yan rüzgarda burnu çizgiye hizalamak. Rüzgar açıkken başarısız
  inişler normal. Bunu çözmek senin asıl işin.
- **Bu, gerçek bir uçağı uçurmaz.** Sim ile gerçek arasındaki fark (sim-to-real gap) çok büyük. Bu proje RL'i ve
  uçuş kontrolünü anlamak için. Gerçek uçağa giden yol: gerçek fizikli bir sim (JSBSim / ArduPilot SITL), domain
  randomization, ve her zaman bir güvenlik pilotu + klasik otopilot yedeği.

---

## Kurulum (5 dk, bir kere)

Klasörü rover'ın yanına koy:
```
UYGULAMA/
  litter-detector/
  rover-rl/
  plane-rl/          <- burası
```
Rover ile aynı kütüphaneler, aynı venv'i kullanabilirsin:
```bash
cd ~/Coding:Projects/AIML/UYGULAMA/plane-rl
source ~/.venvs/rover/bin/activate     # rover'ın venv'i (":" yüzünden venv klasörün DIŞINDA)
pip install -r requirements.txt        # zaten kuruluysa hızlıca geçer
pytest -q                              # 13 passed = fizik ve görevler sağlam
```

---

## M0: Hiç eğitmeden önce izle (10 dk)

```bash
python src/viewer.py          # http://localhost:8001 açılır (rover 8000'deydi)
```
Henüz eğitilmiş run yok, o yüzden pilot otomatik **classic autopilot** seçili gelir. Task'ı `mission` yap,
"New episode"a bas. Bu uçağı kalkıp rotayı dönüp inerken göreceksin.

Bu klasik otopilot `src/plane/autopilot.py`: birkaç P kontrolcü ve birkaç `if`. Öğrenme yok. İki işi var:
1. Her görevin bu simde **uçulabilir** olduğunu kanıtlıyor. RL başarısızsa sorun fizikte değil, eğitimde.
2. **Yenmen gereken taban çizgisi.** "ML kullandım" demek yetmez; klasik çözümden daha iyi mi, onu ölçeceksin.

Pilotu `random` yap: rastgele çubuk oynatınca uçak hemen kayboluyor. RL'in başlangıç noktası bu.

Wind'e 5, gust'a 1 yaz ve otopilotu tekrar izle. Rüzgarda klasik otopilot da bazen inişi kaçırıyor. Not al.

---

## RL'in 5 kelimesi, bu projede

| Kelime | Burada |
|---|---|
| **Observation** | Her adımda 21 sayı (`src/plane/env.py`, `_obs`): yerde mi, yükseklik, dikey hız, hız hatası, **irtifa hatası** (rotanın istediği irtifaya göre), **iz hatası** (sin/cos), **çizgiden sapma** (cross-track), yatış, hücum açısı, gaz, uçuş yolu açısı, bacağın sonuna kalan mesafe, sıradaki dönüşün yönü, faz (kalkış/rota/iniş), önceki aksiyon, burun ile çizgi arasındaki açı (yan rüzgarda "crab"). Uçak haritayı görmüyor; sadece "çizgiye göre neredeyim" bilgisini görüyor. |
| **Action** | 3 sayı, [-1, 1]: hücum açısı komutu (burun yukarı/aşağı), yatış komutu (yerde burun tekerleği), gaz. |
| **Reward** | Her adım: rotada ilerlenen her metre için +, çizgiden sapma / irtifa hatası / hız hatası / sert çubuk hareketleri / stall için −. Bacak bitince +2, görev bitince +50, iyi iniş için +50'den fazla (ne kadar yumuşak ve ortadaysa o kadar). Çakılma −50, rotadan kopma −30, sert iniş −10. Ağırlıklar `env.py` içinde `DEFAULTS`. |
| **Episode** | Bir deneme: başarı, çakılma, kaybolma veya süre dolana kadar (cruise 60 s, mission 320 s). |
| **Policy** | 128x128 sinir ağı: 21 sayı girer, 3 sayı çıkar. |

**Neden her görevde aynı observation?** Çünkü bir görevde eğittiğin ağı bir sonrakinde **kaldığı yerden**
eğitebiliyorsun (`--init`). Önce düz uçmayı, sonra dönmeyi, sonra inmeyi öğretmek: buna **curriculum learning** denir.
Bir çocuğa önce yürümeyi sonra koşmayı öğretmek gibi.

**Bitiş koşulları** (`env.py`, `step` içinde): pist dışına teker koymak veya 3 m/s'den sert inmek = çakılma.
Final'de piste hiç değmeden pistin sonunu geçmek = "overshot". Çizgiden 200 m sapmak = kayboldu.

---

## M1: Dengeli uçuş (aşama 1)

```bash
python src/train.py --name s1_cruise --task cruise --steps 300000
```
Görev: rastgele bir yönde, rastgele irtifada uzun düz bir çizgi. Uçak çizgiden biraz yanlış yönde başlıyor.
60 saniye boyunca çizgiye otur, irtifayı ve hızı tut. Sakin hava.

Eğitim çalışırken viewer'ı aç (`python src/viewer.py`), run olarak `s1_cruise`'u seç. Eğriler canlı güncellenir,
her ~50k adımda bir snapshot düşer. **İlk snapshot ile sonuncuyu karşılaştır.** Bu, RL'i anlamanın en iyi yolu.

Bitince:
```bash
python src/evaluate.py runs/s1_cruise
```
RL, klasik otopilot ve rastgele pilotu aynı 100 yeni seed'de karşılaştırır.

Sonra **rüzgar ekle**, aynı ağdan devam et:
```bash
python src/train.py --name s1_wind --task cruise --wind 4 --gust 0.8 --init runs/s1_cruise --steps 300000
python src/evaluate.py runs/s1_wind
python src/evaluate.py runs/s1_cruise --wind 4 --gust 0.8     # rüzgarsız eğitilen, rüzgarda ne yapıyor?
```
Not: `--init` ile `--steps` "bu kadar **daha**" demek.

**Kendine sor:** Viewer'da gaz çubuğu titriyor mu? Yatış sürekli sağa sola mı gidiyor? (`w_smooth` bunu cezalandırıyor.)

---

## M2: Rota takibi (aşama 2)

```bash
python src/train.py --name s2_circuit --task circuit --init runs/s1_wind --wind 4 --gust 0.8 --steps 1000000
```
Görev: paternin havadaki 4 bacağı (upwind tırmanış, crosswind, downwind, base). Her episode rastgele bir bacakta başlar.
Bacağın sonuna 30 m kala bir sonrakine geçilir.

İzlerken bak: **dönüşleri önceden mi başlatıyor**, yoksa köşeyi geçip sonra mı dönüyor? Observation'da
"sıradaki dönüşün yönü" var; onu kullanmayı öğrenmesi zaman alır. Dönüşlerde irtifa düşüyor mu?
(Yatışta kaldırmanın bir kısmı yana gider; burnu biraz kaldırması gerekir.)

---

## M3: Otonom iniş (aşama 3, en zoru)

Önce **sakin havada**:
```bash
python src/train.py --name s3_land --task land --init runs/s2_circuit --wind 0 --gust 0 --steps 1000000
python src/evaluate.py runs/s3_land
```
Görev: final yaklaşmasında başla (60 m, 6° süzülüş), piste in. İyi iniş = pistin üstünde, **1.5 m/s'den yavaş
çöküş**, kanatlar düz (<10°), burun piste hizalı (<20°).

Viewer'da yan profile bak: mavi çizgi kesikli çizgiyi (süzülüş yolu) takip ediyor mu? Yere 5 m kala ne yapıyor?
İyi bir pilot burnu hafif kaldırıp gazı keser (**flare**). Policy'nin bunu kendi bulması lazım; kimse ona "flare yap"
demedi, sadece sert çöküşü cezalandırdık.

`evaluate.py` çıktısındaki `touchdown sink` sütununa ve sonuç sayımlarına bak:
- çok `overshot` = süzülüşte fazla yüksek/hızlı, piste yetişemiyor
- çok `hard landing` = flare yok
- `crash: touched down off the runway` = yanal hizalama sorunu

Sonra rüzgarı aç:
```bash
python src/train.py --name s3_land_wind --task land --init runs/s3_land --wind 4 --gust 0.8 --steps 1000000
```
Yan rüzgarda uçak **yengeç gibi** (burun rüzgara dönük) yaklaşmalı ama teker koyarken burnu piste çevirmeli.
Bu gerçek pilotlar için de zor. Burada başarı oranı düşerse şaşırma; bunu iyileştirmek bu projenin gerçek mühendisliği.

---

## M4: Kalkış (aşama 4)

```bash
python src/train.py --name s4_takeoff --task takeoff --init runs/s3_land_wind --wind 4 --gust 0.8 --steps 500000
```
Görev: pistin başında duruyor. Gaz ver, burun tekerleğiyle çizgide kal, yeterli hızda burnu kaldır, upwind boyunca tırman.
Pistin sonuna kadar kalkamazsa veya pistten çıkarsa çakılma.

**Önemli deney:** Kalkışı öğrendikten sonra aynı modeli inişte test et:
```bash
python src/evaluate.py runs/s4_takeoff --task land
```
İniş başarısı düştüyse bu **catastrophic forgetting**: ağ yeni görevi öğrenirken eskisini unuttu.
Sinir ağlarının bilinen bir problemi. Çözüm M5.

---

## M5: Tam görev, final sınavı

```bash
python src/train.py --name s5_mission --task mission --init runs/s4_takeoff --wind 4 --gust 0.8 --steps 2000000
python src/evaluate.py runs/s5_mission            # tam uçuş: hep pistten başlar
```
`mission` görevinde episode'ların %30'u pistte durarak başlar, geri kalanı rotanın rastgele bir bacağında (final dahil).
Böylece ağ her adımda tüm aşamaları **karışık** görür ve hiçbirini unutmaz. Bitiş: iyi iniş.
Ama viewer ve `evaluate.py` mission'ı varsayılan olarak **hep pistten** başlatır: sınav tam uçuştur.
Eğitimdeki gibi rastgele bacaktan başlatmak için viewer'da "mission start = random leg", evaluate'te `--random-start`.

Viewer'da task = mission, "mission start" = runway (varsayılan), seed'i değiştirerek birkaç episode izle. Kalkış → patern → iniş, tek ağ.

Son olarak klasik otopilotla dürüstçe karşılaştır: `evaluate.py` aynı seed'lerde ikisini yan yana veriyor.
Hangi koşulda RL daha iyi, hangisinde daha kötü? Rüzgarı 6'ya çıkar (`--wind 6 --gust 1.2`), ikisi de nasıl bozuluyor?

---

## M6: Ödül mühendisliği deneyleri (asıl öğrenme burada)

Ödül ağırlıklarını config'ten değiştirebilirsin. `configs/ppo.yaml` kopyala, `env:` altına ekle:
```yaml
env:
  task: land
  w_smooth: 0.0        # yumuşak kontrol cezası kapalı
```
```bash
python src/train.py --name exp_nosmooth --config configs/my_exp.yaml --init runs/s2_circuit
```
Denemeye değer olanlar (her seferinde **tek** şeyi değiştir, sonucu not et):
1. `w_smooth: 0` → aksiyonlar titreşir mi? Gerçek servolar bunu kaldırır mı?
2. `w_progress: 0.2` (10 kat) → hız/irtifa hatalarını umursamadan "dalıp hızlanmayı" öğrenir mi? Bu **reward hacking**.
3. `land_max_sink: 3.0` → inişi kolaylaştırınca flare'i hiç öğrenmiyor mu?
4. `--init` olmadan, direkt `--task mission` ile sıfırdan eğit. Curriculum gerçekten fark ettiriyor mu?
5. `gamma: 0.99` vs `0.995`: uzun episode'larda ne değişiyor?

Her run'ı bir tabloya yaz (run adı, neyi değiştirdin, success/crash/sink, ne gördün). Rover'daki gibi run'ların senin laboratuvar defterin;
`train.py` aynı isimle üstüne yazmana izin vermez.

---

## Eğrileri okumak

Viewer'ın altındaki 3 grafik (son 100 episode ortalaması):
- **episode reward** yükseliyor ama **success** artmıyorsa: ödülü başka yoldan topluyor (hack mi?), viewer'da izle.
- **crash** önce yükselip sonra düşüyorsa normal: önce cesaretleniyor, sonra hatalarından öğreniyor.
- Hiç kıpırdamıyorsa: `--init` vermeyi unuttun mu? Ya da adım sayısı az.

Daha detaylı: `tensorboard --logdir runs` (entropy, value loss, explained variance).

---

## Dosyalar

```
src/plane/aircraft.py   fizik: kaldırma/sürükleme/stall, rüzgar+gust, yer fazı, teker koyma
src/plane/mission.py    pist, patern waypoint'leri, çizgiye göre konum hesabı (guidance)
src/plane/env.py        Gymnasium ortamı: görevler, observation, ödül, bitiş koşulları   <- en çok burayı oku
src/plane/autopilot.py  klasik otopilot (taban çizgisi)
src/train.py            PPO eğitimi (--task, --init, --wind, --gust, --steps)
src/evaluate.py         RL vs otopilot vs rastgele, aynı seed'lerde
src/viewer.py           tarayıcıda izleme, http://localhost:8001
configs/ppo.yaml        PPO ayarları + ortam ayarları
tests/test_env.py       fizik ve görev testleri
```

## Sorun giderme

- `ModuleNotFoundError`: venv aktif değil → `source ~/.venvs/rover/bin/activate`
- Viewer'da "no trained run yet": henüz model yok, pilotu `classic autopilot` seç.
- Port meşgul: `python src/viewer.py --port 8002`
- Eğitimi GPU'da (MPS) yapma: ağ çok küçük, CPU daha hızlı. Rover'da da böyleydi.
