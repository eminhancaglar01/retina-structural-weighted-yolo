# Retina damar kopukluğu tespiti ve topolojik onarım

Bu araştırma, retina damar maskelerindeki kontrollü kopuklukları YOLO26n ile tespit eder ve tespit edilen bölgelerde güvenli bağlantı adaylarını değerlendirir. Model girdisi retina yeşil kanalı, gri görüntü ve bozulmuş damar maskesinden oluşan 512 × 512 parçadır. Onarım tam görüntü koordinatlarında yapılır.

Özgün katkı, kopuklukların yapısal önemini model eğitiminde kullanmaktır. S, global ve 64, 128, 256 piksel yarıçaplarda ölçülen bağlantı kayıplarının ortalamasıdır. Yapısal, çap ağırlıklı, birleşik ve konum düzeyinde rastgele ağırlıklı kontrol koşulları standart YOLO26n ile karşılaştırıldı. Eğitim ağırlıkları pozitif BCE, CIoU ve L1 terimlerine eşleştirmeden sonra uygulanır. V2 onarım yön, kalınlık, yerel kontrast ve alternatif köprü adaylarını birlikte değerlendirir.

Paket 17 tam eğitim koşusunun sayısal kayıtlarını içerir. Nihai FIVES karşılaştırmasında beş aile seed 42, 43 ve 44 üzerinden aynı 1.400 test parçasında değerlendirildi. Bu test bölümü projenin önceki aşamasında da kullanılmıştı. Sonuçlar kontrollü kopukluk deneyine aittir. [Eğitim envanteri](results/training_inventory.json) · [Nihai tespit tablosu](results/final_family_test/seed_sonuclari.csv) · [Düzeltilmiş onarım sonuçları](results/final_test_corrected/repair_comparison.csv)

## Nihai FIVES tespit sonuçları

Her hücre seed 42, 43 ve 44 için ortalama ± örnek standart sapmasını gösterir. Aynı 200 resmî FIVES test kaynağından türetilen 1.400 parça kullanıldı. Bu test kümesi projenin önceki aşamasında da kullanıldı. Sabit eşikli ölçümlerde güven eşiği 0,25 ve IoU eşleştirme eşiği 0,50’dir. mAP standart protokolle, yapısal ağırlıklı Recall ortak 1 + 2S ile hesaplandı. Yanlış pozitif satırı koşu başına kutu sayısını, diğer satırlar yüzde değerlerini gösterir. [Aile özetlerinin kaynak CSV’si](results/final_family_test/aile_ozetleri.csv)

| Ölçüt | Standart | Yapısal λ=8 | Yalnız çap | Yapısal × çap | Rastgele λ=8 |
|---|---:|---:|---:|---:|---:|
| mAP50 | 98,955 ± 0,030 | 99,259 ± 0,508 | 98,967 ± 0,028 | 98,972 ± 0,016 | 98,963 ± 0,016 |
| mAP50–95 | 83,535 ± 0,082 | 83,792 ± 0,459 | 83,876 ± 0,079 | 83,669 ± 0,174 | 83,588 ± 0,224 |
| Precision | 99,280 ± 0,171 | 98,924 ± 0,293 | 98,679 ± 0,246 | 99,225 ± 0,334 | 99,089 ± 0,410 |
| Recall | 99,472 ± 0,127 | 99,500 ± 0,250 | 99,556 ± 0,127 | 99,556 ± 0,048 | 99,611 ± 0,173 |
| F1 | 99,376 ± 0,041 | 99,211 ± 0,110 | 99,115 ± 0,172 | 99,390 ± 0,187 | 99,349 ± 0,204 |
| Yapısal ağırlıklı Recall | 99,507 ± 0,125 | 99,547 ± 0,220 | 99,591 ± 0,117 | 99,589 ± 0,061 | 99,636 ± 0,169 |
| İnce damar Recall [7, 12) px | 98,564 ± 0,346 | 98,639 ± 0,680 | 98,866 ± 0,393 | 98,866 ± 0,227 | 98,942 ± 0,472 |
| Yanlış pozitif (FP) | 8,667 ± 2,082 | 13,000 ± 3,606 | 16,000 ± 3,000 | 9,333 ± 4,041 | 11,000 ± 5,000 |

## Veri kaynağı

FIVES’in sürüm 1 kaydı ve veri seti makalesi veri kaynağıdır. Arşivi yerelde açın ve özgün train/test ayrımını koruyun. Paket görüntü veya maske içermez. [Resmî Figshare kaydı](https://doi.org/10.6084/m9.figshare.19688169.v1) · [Scientific Data makalesi](https://doi.org/10.1038/s41597-022-01564-3)

~~~text
data/raw/fives/
  train/
    Original/
    Ground truth/
  test/
    Original/
    Ground truth/
~~~

## Ortam ve kurulum

| Bileşen | Denetlenen sürüm |
|---|---|
| Python | 3.13.3, Windows x64 |
| PyTorch / TorchVision | 2.11.0+cu128 / 0.26.0+cu128 |
| CUDA çalışma zamanı / cuDNN | 12.8 / 9.19.0 |
| GPU / NVIDIA sürücüsü | GeForce RTX 4050 Laptop / 621.47 |
| Ultralytics | 8.4.228 |
| NumPy / SciPy | 2.5.4 / 1.18.1 |
| OpenCV paketi / Matplotlib | 5.1.0.95 / 3.11.2 |
| scikit-image / Pillow | 0.26.0 / 13.0.0 |

Tam paket listesi ve kurulu dağıtım üstverileri [ortam kaydında](docs/ortam.json) ve [bağımlılık envanterinde](docs/bagimlilik_envanteri.csv). Aşağıdaki PowerShell komutları teslim klasörünün kökünden çalıştırılır. Eğitim protokolü CUDA BF16 destekli GPU gerektirir. Windows için kaydedilen bağımlılık kısıtları verilmiştir. Başka platformlarda PyTorch tekerleğini platforma uygun resmî dizinden seçin. Bu teslimde ikinci bir işletim sisteminde kurulum veya eğitim denenmedi. [Resmî PyTorch kurulum matrisi](https://pytorch.org/get-started/previous-versions/)

~~~powershell
py -3.13 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt -c constraints-win-cu128.txt
& ./.venv/Scripts/python.exe -m pip check
& ./.venv/Scripts/python.exe retina.py check
~~~

## Veri hazırlama

Eğitim hazırlığı kayıtlı 480 eğitim ve 118 doğrulama kaynağını kullanır. Test hazırlığı resmî 200 test kaynağından önceki prosedürle parçaları oluşturur. İlgili hedef zaten varsa betik yazmayı reddeder. Üretilen manifestler tarihsel SHA-256 kimliklerine karşı doğrulanır. Paket, mevcut tam manifesti ve parçaları içermediği için veri olmadan bu adımlar çalışmaz. Aynı işlenmiş veri setine yerel olarak sahipseniz beklenen dizinlere yerleştirip hazırlığı atlayabilirsiniz.

~~~powershell
& ./.venv/Scripts/python.exe retina.py prepare --split train
& ./.venv/Scripts/python.exe retina.py prepare --split test
~~~

İsteğe bağlı veri incelemesi, iskelet çıkarımı ve pilot için mevcut betikler sırasıyla çalıştırılabilir. Bu komutlar yerelde rapor çıktısı üretir.

~~~powershell
& ./.venv/Scripts/python.exe src/inspect_dataset.py
& ./.venv/Scripts/python.exe src/analyze_topology.py
& ./.venv/Scripts/python.exe src/prepare_yolo_gap_pilot.py
~~~

## Eğitim

Başlangıç ağırlığını kullanım koşullarıyla birlikte resmî yayından sağlayın. Eğitim girişi bu dosyayı otomatik indirmez. 80 sınıflı COCO başlangıç dosyasının SHA-256 kimliği [deney yapılandırmasında](config/experiment.json) yer alır. Protokol 50 epoch, 512 piksel, batch 8 ve BF16 kullanır. Önceki optimizer çözümü AdamW’dir. [Ultralytics resmî YOLO26n ağırlığı](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)

~~~powershell
& ./.venv/Scripts/python.exe retina.py train --family standart --seed 42 --initial weights/yolo26n.pt
& ./.venv/Scripts/python.exe retina.py train --family lambda_8 --seed 42 --initial weights/yolo26n.pt
& ./.venv/Scripts/python.exe retina.py train --family lambda_8 --seed 42 --initial weights/yolo26n.pt --resume
~~~

Aile seçenekleri standart, lambda_2, lambda_4, lambda_8, diameter_only, structural_diameter ve random_lambda_8. Rastgele kontrol, seed’den bağımsız sabit eşleştirmeyi yeniden kurar ve arşivdeki ağırlık özetini kontrol eder. Yeni koşular runs/portable/training altında kalır. Resume, aynı yerel koşunun tamamlanmamış last.pt dosyası ve planını gerektirir.

## Değerlendirme

Bir eğitilmiş checkpoint ve ilgili işlenmiş parçalar gerekir. Komutlar sabit güven 0,25 ve IoU 0,50 ile tek checkpoint değerlendirmesi yapar. Standart mAP ve gerçek 1 + 2S ile ağırlıklı Recall raporlanır. Testte kutular gerçek dolgu ve ölçekle özgün parça koordinatına döndürülür. Uygulama test komutu ayrıca mevcut test etiketlerini gerektirir. Tarihsel 15 checkpoint karşılaştırması ve bootstrap için paketlenmiş CSV dosyaları kullanılabilir.

Her koşunun çıktısı `runs/portable/evaluation/<bölüm>/<aile>/seed_<seed>/` altında saklanır. Aynı bölüm, aile ve seed için var olan çıktı korunur.

~~~powershell
& ./.venv/Scripts/python.exe retina.py evaluate --split val --name lambda_8 --seed 42 --checkpoint weights/best.pt
& ./.venv/Scripts/python.exe retina.py evaluate --split test --name lambda_8 --seed 42 --checkpoint weights/best.pt
~~~

## Onarım

Fotoğraf ve ikili damar maskesi aynı boyutta olmalı. Kutu JSON’u her tespit için tam maske koordinatlarında x0, y0, x1, y1 ve güven değerini içeren beş elemanlı dizilerden oluşur. Parça koordinatındaki kutu önce ölçek ve dolgudan arındırılmalı, sonra parça başlangıcı eklenmelidir. Komut mevcut kutuları kullanır. Tespit üretmek için eğitilmiş checkpoint gerekir. Donmuş V1 ve V2 ayarları config altında sağlanır.

~~~powershell
& ./.venv/Scripts/python.exe retina.py repair --version v2 --photo yerel/retina.png --mask yerel/maske.png --boxes yerel/kutular.json --output runs/onarilmis.png --audit runs/onarim.json
~~~

[Yapısal kayıp](docs/yapisal_kayip.md) · [Onarım V1](docs/onarim_v1.md) · [Onarım V2](docs/onarim_v2.md) · [Lisans notları](docs/LISANSLAR.md)

## Arşiv betikleri

src altındaki tarihsel toplu betikler araştırma kayıtlarını belgelemek için saklandı. Bazıları özgün çalışma dizinindeki checkpoint, ara çıktı, önbellek veya SHA-256 zincirini gerektirir. Temiz teslim kopyasında yukarıdaki retina.py girişini kullanın. results/training altındaki args.json dosyalarında bilgisayara özgü proje kökü yer tutucuyla değiştirildi. Dosyalar geçmiş ayarları incelemek içindir. Başka bir makinede tarihsel bir optimizer durumunu doğrudan sürdürmek için yerel koşunun yol ve checkpoint kimlikleri de eşleşmelidir.
