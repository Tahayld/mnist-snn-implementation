# MNIST Spike Encoding ve E/I LIF Ağı

Bu proje, MNIST görüntülerini iki farklı yöntemle spike dizilerine dönüştürür,
üretilen giriş spike'larından görüntüyü yeniden oluşturur ve giriş spike'larını
rastgele bağlantılı, conductance-based Excitatory–Inhibitory (E/I) LIF ağına
uygular.

Kod; MNIST IDX dosyası okuyucusunu, Rate Coding ve TTFS encoder/decoder
işlemlerini, rastgele bağlantı matrislerini ve LIF güncellemelerini açıkça
uygular. Brian/Brian2, BindsNET, snnTorch veya torchvision kullanılmaz.

> **Kapsam:** Bu çalışma öğrenme algoritması içermez. STDP ve adaptif eşik
> uygulanmamıştır. E/I bağlantıları sabit kalır. Ağ, Diehl & Cook çalışmasındaki
> bazı conductance-based LIF parametrelerini kullanan sadeleştirilmiş bir
> uygulamadır; makalenin tam mimarisinin yeniden üretimi değildir.

## 1. Özellikler

- MNIST'in 28×28 görüntülerini 784 giriş kanalına dönüştürme.
- Bernoulli tabanlı ayrık-zaman Rate Coding.
- Time-To-First-Spike (TTFS) kodlama.
- Rate ve TTFS spike dizilerinden 28×28 görüntü geri oluşturma.
- Toplam E/I işleme nöronu, eksitatör nöron ve inhibitör nöron sayısını
  komut satırından belirleme.
- İnhibitör nöron kimliklerini rastgele seçme.
- Input→E, E→I ve I→E bağlantı matrislerini oluşturma ve görselleştirme.
- Conductance-based E/I LIF simülasyonu.
- Giriş spike raster grafikleri, E/I ağ spike raster grafikleri ve `.npz`
  sonuç dosyaları kaydetme.

## 2. Ağ mimarisi

Giriş katmanı sabit olarak 784 nörondur. Bu sayı, işleme katmanındaki
`n_total` değerine dahil değildir.

```text
MNIST image (28×28)
        │
        ▼
784 input spike channels
        │
        │ Input → E (dense, positive random weights)
        ▼
Excitatory population (n_exc)
        │
        │ E → I (random, probability p_ei)
        ▼
Inhibitory population (n_inh)
        │
        │ I → E (random, probability p_ie)
        └──────────────────────► Excitatory population
```

Mevcut kodda:

| Bağlantı | Durum |
|---|---|
| Input → E | Tam bağlantılı; her E nöronunun giriş ağırlıkları toplamı 78'e normalize edilir. |
| E → I | `p_ei` olasılığıyla rastgele bağlantı |
| I → E | `p_ie` olasılığıyla rastgele bağlantı |
| Input → I | Yok |
| E → E | Yok |
| I → I | Yok |

E→I ve I→E matrislerinde, hiç bağlantı almayan hedef nöronlara en az bir
bağlantı eklenir. Bu nedenle gerçekleşen bağlantı yoğunluğu (`realized density`)
`p_ei` veya `p_ie` değerinden biraz farklı olabilir.

İnhibitör kimlikleri `0 ... n_total-1` aralığından tekrarsız seçilir. Kalan
kimlikler eksitatör olarak atanır. Global ID'ler bu iki popülasyon arasında
ortak tek bir ID uzayını kullanır.

## 3. Kullanılan LIF parametreleri

Kodda kullanılan temel parametreler:

| Parametre | Eksitatör | İnhibitör |
|---|---:|---:|
| Resting potential | -65 mV | -60 mV |
| Reset potential | -65 mV | -45 mV |
| Threshold | -52 mV | -40 mV |
| Membrane time constant | 100 ms | 10 ms |
| Refractory period | 5 ms | 2 ms |
| Excitatory reversal potential | 0 mV | 0 mV |
| Inhibitory reversal potential | -100 mV | -85 mV |

Sinaptik iletkenlik zaman sabitleri `tau_ge = 1 ms` ve `tau_gi = 2 ms` olarak
kullanılır. Başlangıç membran potansiyelleri, orijinal kaynak kodundaki gibi
`v_rest - 40 mV` değerinde başlatılır. Sinaptik iletkenlikler üstel azalma ile
zaman adımlarında güncellenir.

## 4. Gereksinimler

- Conda veya Miniconda
- Python 3.10 (ortam dosyası tarafından kurulur)
- NumPy
- Matplotlib
- MNIST IDX veri dosyaları

## 5. Kurulum (Windows / PowerShell)

Repository klasöründe PowerShell açın.

```powershell
conda env create -f environment.yml
conda activate mnist-snn
```

Ortam daha önce oluşturulduysa:

```powershell
conda activate mnist-snn
```

## 6. MNIST veri setini hazırlama

Orijinal MNIST IDX dosyalarını `data/MNIST/` klasörüne yerleştirin. Program
hem `.gz` uzantılı sıkıştırılmış dosyaları hem de sıkıştırılmamış dosyaları
kabul eder.

Beklenen dosyalar:

```text
data/
└── MNIST/
    ├── train-images-idx3-ubyte.gz
    ├── train-labels-idx1-ubyte.gz
    ├── t10k-images-idx3-ubyte.gz
    └── t10k-labels-idx1-ubyte.gz
```

MNIST veri dosyaları bu Git deposuna dahil edilmez. Kaynak: http://yann.lecun.com/exdb/mnist/

## 7. Çalıştırma

Test setindeki ilk görüntüyü varsayılan 100 işleme nöronuyla çalıştırmak:

```powershell
python src/mnist_snn_rate_ttfs.py --data-dir ./data/MNIST --split test --index 0 --num-images 1 --n-total 100 --n-exc 80 --n-inh 20 --show
```

Örnek olarak 200 işleme nöronu (150 E + 50 I) kullanmak:

```powershell
python src/mnist_snn_rate_ttfs.py --data-dir ./data/MNIST --split test --index 0 --num-images 1 --n-total 200 --n-exc 150 --n-inh 50 --p-ei 0.10 --p-ie 0.90 --show
```

Kullanılabilir bütün parametreleri görmek için:

```powershell
python src/mnist_snn_rate_ttfs.py --help
```

`n_total` mutlaka `n_exc + n_inh` toplamına eşit olmalıdır. `--data-dir`,
`--split`, `--index`, `--num-images`, `--duration-ms`, `--dt-ms`,
`--max-rate-hz`, `--n-total`, `--n-exc`, `--n-inh`, `--p-ei`, `--p-ie`,
`--ttfs-input-gain`, `--seed`, `--out-dir` ve `--show` parametreleri
kullanılabilir.

## 8. Çıktılar

Varsayılan çıktı klasörü `mnist_snn_output/` olur. Program her görüntü için:

- Orijinal görüntü, Rate ile geri oluşturulan görüntü ve Rate input raster'ı
- Orijinal görüntü, TTFS ile geri oluşturulan görüntü ve TTFS input raster'ı
- Rate E/I ağ spike raster'ı
- TTFS E/I ağ spike raster'ı
- Spike dizilerini, geri oluşturulan görüntüleri ve bağlantı matrislerini
  içeren sıkıştırılmış `.npz` dosyası

Ayrıca ilk oluşturulan ağ için `connectivity_matrices.png` kaydedilir.
Bağlantı matrisi grafiğinin üst satırı bağlantı var/yok bilgisini, alt satırı
sinaptik ağırlıkları gösterir.

`--show` görsel pencerelerini açar. Çıktılar ayrıca dosyaya kaydedilir.

## 9. Kodlama ve çözümleme özeti

### Rate Coding

Piksel şiddeti `I/255` ile normalize edilir. Spike oranı
`rate = normalized_pixel * max_rate_hz` olarak belirlenir. Her `dt` adımında
spike olasılığı `p = rate * dt_seconds` ile Bernoulli örneklemesi yapılır.
Bu uygulama doğrudan Poisson dağılımından örnekleme yapmaz; küçük zaman
adımlarında Poisson sürecine yaklaşan ayrık-zaman Bernoulli yöntemidir.

Decode işleminde gözlenen toplam spike sayısı sunum süresine bölünerek
frekans tahmin edilir ve `max_rate_hz` ile normalize edilir.

### TTFS

Her sıfırdan büyük piksel için tek spike üretilir. Daha parlak piksel daha erken
spike verir. Spike indeksi `round((1 - normalized_pixel) * (n_steps - 1))`
formülüyle hesaplanır. Decode işleminde ilk spike indeksi bulunup aynı eşleme
tersine çevrilir.

### Görüntü geri oluşturmanın kapsamı

Görüntü geri oluşturma, 784 giriş nöronunun spike dizilerinden yapılır. Rastgele
bağlantılı ve öğrenmesiz E/I ağının çıkış nöronları için piksel eşlemesi
bulunmadığından E/I çıkış spike'larından görüntü oluşturulmaz.

## 10. Rastgelelik ve tekrarlanabilirlik

`--seed` parametresi rastgele sayı üreteçlerinin başlangıç tohumunu belirler.
Aynı seed ve aynı ayarlarla aynı rastgele seçimler yeniden üretilebilir.
Her görüntü için yeni bir ağ oluşturulur; aynı görüntünün Rate ve TTFS
simülasyonlarında ise aynı ağ ve aynı bağlantı matrisleri kullanılır.

## 11. Bilinen kapsam sınırlamaları

- Öğrenme, STDP ve sınıflandırma uygulanmaz.
- Kod, makaledeki tam Diehl–Cook bağlantı topolojisini birebir uygulamaz.
- İnhibitör nöronlar giriş katmanından doğrudan spike almaz.
- E/I çıkışları rastgele bağlantılar nedeniyle belirli pikselleri temsil etmez.
- `--show` görüntü ve bağlantı matrisi pencerelerini açar; E/I raster grafikleri
  dosyaya kaydedilir.

## Kaynak

Diehl, P. U. & Cook, M. (2015), *Unsupervised learning of digit recognition
using spike-timing-dependent plasticity*, Frontiers in Computational
Neuroscience. https://doi.org/10.3389/fncom.2015.00099

## 12. GitHub'a yükleme

Bu proje klasörü yerel bir Git deposu olarak başlatılmıştır (`main` branch).
GitHub'a yüklemek için:

1. GitHub hesabınızda `mnist-snn-implementation` adında boş bir repository
   oluşturun. GitHub tarafında README, `.gitignore` veya license eklemeyin;
   bunlar bu klasörde zaten bulunuyor.
2. PowerShell'de proje klasöründe kendi Git kimliğinizi ayarlayın ve ilk commit'i
   oluşturun:

```powershell
git config user.name "Ad Soyad"
git config user.email "GitHub e-posta adresiniz"
git add .
git commit -m "Initial MNIST SNN implementation"
```

3. GitHub repository adresinizi remote olarak ekleyip gönderin:

```powershell
git remote add origin https://github.com/KULLANICI_ADIN/mnist-snn-implementation.git
git push -u origin main
```

Repository'yi hocanızla paylaşmak için public oluşturabilir veya private tutup
hocanızı collaborator olarak ekleyebilirsiniz. Erişim tercihini siz belirleyin.
