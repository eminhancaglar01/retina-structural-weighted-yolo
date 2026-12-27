# YOLO26n için yapısal hata duyarlı kayıp

Deney, FIVES eğitim bölümünden ayrılmış 3.360 eğitim ve 826 doğrulama görüntü parçasını kullanır. Her pozitif parçada bir kontrollü damar kopukluğu ve bir gap kutusu vardır. Standart ve yapısal model aynı veri sürümünden, 480/118 kaynak ayrımından ve COCO ön eğitimli YOLO26n ağırlık dosyasından başlar. Başlangıç dosyası ve veri manifesti SHA-256 değerleri yeniden üretim kaydında bulunur.

## Kurulu sürümün kaybı

Ultralytics **8.4.228** içinde DetectionModel, YOLO26n için E2ELoss oluşturur. Bu yapı ayrı one-to-many ve one-to-one v8DetectionLoss örneklerini birleştirir. TaskAlignedAssigner, sınıf puanı ve kutu örtüşmesini kullanır. Eşleştiricinin \(\alpha=0{,}5\) ve \(\beta=6\) parametreleri, one-to-many için \(\mathrm{topk}=10\), one-to-one için \(\mathrm{topk}=7\) ve ikinci seçimde \(\mathrm{topk2}=1\) değerleri aynen kullanılır. One-to-one başlığı omurgadan ayrılmış özelliklerle çalışır. Karışım, one-to-many payını başlangıçta 0,8 olarak alır ve eğitim ilerledikçe 0,1'e düşürür. One-to-one payı toplamı 1'e tamamlar.

Sınıflandırma kaybı, eşleştiricinin ürettiği yumuşak hedef puanlarıyla hesaplanan BCE'dir. Kutu kaybı CIoU kullanır. Bu mimaride \(\mathrm{reg\_max}=1\) olduğundan konumlandırmanın üçüncü bileşeni, görüntü boyutuyla normalize edilen sol, üst, sağ ve alt uzaklıklar üzerindeki L1 kaybıdır. Ultralytics bu bileşeni l1_loss adıyla kaydeder ve dfl katsayısıyla ölçekler.

## Yapısal ağırlığın uygulanması

Her kopukluk için \(S=(C_{64}+C_{128}+C_{256}+C_{\mathrm{global}})/4\) ve \(w=1+2S\) kullanılır. Eğitimdeki pozitif kopuklukların ham ağırlık ortalaması \(\bar w_{\mathrm{train}+}\) olarak alınır. Her pozitif eğitimin ağırlığı \(u_i=w_i/\bar w_{\mathrm{train}+}\) olur. Negatif parçaların ağırlığı 1'dir. Doğrulama kaybı standart ağırlıksız EMA modeliyle hesaplanır.

Bir başlık için \(q_{ac}\), eşleştiricinin \(a\) konumunda \(c\) sınıfına verdiği orijinal hedef puanıdır. Payda \(D=\max(1,\sum_{a,c}q_{ac})\) olarak kalır. Sınıflandırmada eşleştirilmiş, \(q_{ac}>0\) olan sınıf konumunun BCE katkısı \(u_i\) ile çarpılır. Arka plan konumları ve puanı sıfır olan sınıflarda çarpan 1'dir. CIoU ve L1 için konumun regresyon ağırlığı \(u_i\sum_c q_{ac}\) olur. Kutu ve L1 terimlerinde aynı \(D\), sınıflandırma teriminde aynı BCE hedefleri kullanılır. Başlık kazançları, epoch zamanlaması ve batch ölçeklemesi Ultralytics'e bırakılır.

Standart kayıp, bütün \(u_i=1\) durumudur. Böylece modelin gördüğü hedefler, TAL seçimleri ve arka plan cezası iki deneyde aynıdır. Yapısal deney, seçilmiş pozitif tahminlere uygulanan yerel çarpanı değiştirir.

## Kod ve teknik doğrulama

- **src/structural_yolo_loss.py** manifest eşleştirmesini, eğitim pozitiflerine göre normalizasyonu ve iki başlıkta kullanılan kayıp bileşenini içerir.
- **src/train_structural_yolo.py** başlangıç dosyası ve veri özetlerini doğrular, standart deneyin eğitim ayarlarını yükler ve kısa GPU testinden sonra asıl eğitimi yürütür.
- **src/test_structural_yolo_loss.py** her iki başlıkta birim ağırlık eşitliğini, pozitif gradyan değişimini, arka plan davranışını, batch sırası ve yatay çevirme altında gerçek veri eşleşmesini, başlık zamanlamasını ve CUDA BF16 uyumluluğunu sınar.
- **src/evaluate_structural_yolo.py** iki seçili modeli aynı doğrulama görüntülerinde değerlendirir ve kopukluk başına kararları kaydeder.

Kayıp yalnızca öğrenen standart DetectionModel örneğine takılır. Dönüşümlerden sonraki dosya kimliği ve batch içindeki nesne sayısı ağırlık eşleştirmesinde kullanılır. Bir görüntüde birden fazla gerçek kutu varsa eşleştirme denetimi eğitimi durdurur. Bu tasarım, mevcut tek kopukluklu parça biçimine özgüdür. EMA ve checkpoint mimarisi standarttır. Ağırlıkların yeniden yüklenmesi ve tahmin üretimi normal Ultralytics çıkarımıyla yapılır.

## Karşılaştırma kuralı

Model seçimi doğrulama mAP50–95 ile yapılır. Sabit eşik karşılaştırması güven 0,25 ve IoU 0,50 kullanır. Güven taraması, 0,001 ve üzerindeki tahminlerde aynı IoU ile en iyi F1'i ölçer. Yapısal ağırlıklı Recall, yakalanan gerçek nesnelerin ham \(w\) toplamının bütün gerçek nesnelerin ham \(w\) toplamına oranıdır. Yüksek önem alt grubu, yalnız eğitim pozitiflerinden hesaplanan \(S\) üst çeyrek sınırına eşit veya büyük doğrulama nesneleridir. Doğrulama parçaları aynı kaynaklardan türetilmiş birden çok kesi boyutu içerdiğinden alt grup sonuçları bağımsız hasta gözlemleri olarak yorumlanamaz.

## Deney ayarları

Her iki asıl deney 50 epoch, 512 piksel, batch 8, seed 42, BF16, aynı AdamW ayarı ve aynı öğrenme oranı zamanlamasıyla yürütülür. Eğitimde yatay çevirme olasılığı 0,5'tir. HSV, kanal değişimi, çok görüntülü artırmalar ve diğer geometrik dönüşümler kapalıdır. Resmî FIVES test bölümü bu karşılaştırmanın dışında tutulmuştur.
