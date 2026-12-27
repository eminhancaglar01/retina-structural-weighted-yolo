# Damar onarımı V1 ve V2 karşılaştırması

## Deney düzeni

V1, önceki doğrusal onarım betiği ve kayıtlı ayarlarıyla çalışır. V2 aynı girdi sözleşmesini kullanır. Onarım fonksiyonuna yalnız RGB fundus fotoğrafı, bozulmuş maske ve YOLO kutuları verilir. Referans maske, kontrollü deneyin tam boyutlu çalışma maskesini hazırlamak ve sonuçları ölçmek için dış deney betiğinde kullanılır. Gerçek kopukluk koordinatı yalnız yerel ölçümlerin merkezini belirler.

Standart ve λ=8 seed 42 checkpoint’leri aynı 826 doğrulama parçasında güven 0,25 ile çalıştırılır. Model başına üretilen kutular bir kez kaydedilir ve aynı kutular hem V1’e hem V2’ye verilir. Onarım tam 2048 × 2048 maskede gerçekleşir. YOLO görüş alanı 512 × 512 parçadır. Deney 708 pozitif ve 118 negatif parça içerir. Yüksek yapısal önem sınırı önceden kullanılan S = 0,32336 değeridir.

## Geometri, kanıt ve risk

Zhang–Suen iskeletinde 8-komşulukta derecesi 1 olan uçlar belirlenir. Yönler, uçtan içeri izlenen iskeletten; yarıçaplar, uzaklık dönüşümünden alınır. V2, iki uç arasındaki doğrusal kirişe, uç teğetleriyle yönlendirilen iki kübik Bézier eğrisi ekler. \(a,b\) uçlar, \(u_a,u_b\) dış yönler ve \(d=\|b-a\|\) olmak üzere kontrol noktaları \(a,a+fdu_a,b+fdu_b,b\) biçimindedir. \(f\) için 0,28 ve 0,43 kullanılır. İleri izdüşümü geriye dönen, uzunluğu kirişin 1,24 katını aşan veya toplam yön değişimi 1,65 radyanı aşan eğriler elenir. Doğrusal adayın yön sınırı V1 ile aynıdır. Eğrisel adaylar daha gevşek kiriş yönü eşiğini ancak bu eğri kontrolleriyle birlikte kullanır.

Görüntü kanıtı, adayın yerel normalinde iki yandaki maske dışı yeşil kanal parlaklığı ile orta çizgi arasındaki kontrastı ölçer ve mevcut damar uçlarının kontrastıyla karşılaştırır. Puan, yön uyumu, kalınlık oranı, göreli mesafe, toplam yön değişimi, görüntü kanıtı ve kutu kapsamını birleştirir. Adayın iki tarafındaki kanıt, çizim yarıçapını yer yer daraltabilir. Yarıçap ayrıca uç yarıçaplarının doğrusal ara değerinin ayarda verilen katıyla sınırlandırılır.

V1’in güvenlik kontrolleri korunmuştur. Köprü tek bir 8-bağlantılı ekleme olmalı, uçların iki ayrı bozulmuş maske bileşenine ulaşmalı, üçüncü bir bileşene değmemeli ve uçlardan uzakta mevcut damara temas etmemelidir. Ekleme alanı ve uzamsal sınırlar V1 ile aynıdır. Aynı uç çiftine ait, ekleme maskesi IoU değeri en az 0,75 olan yollar tek teklif sayılır. Kalan iki güvenli yolun puanı birbirine yakınsa onarım reddedilir. Mevcut damar pikselleri korunur.

## Ayar seçimi ve ölçüm

Arama dosyası, eğitim taraması başlamadan önce dört ayarı ve seed 1508 ile seçilen 12 eğitim kaynağını kaydeder. Toplam 84 eğitim parçası iki modelin tahmin kutularıyla kullanılır. Seçim öncelikle yanlış veya belirsiz bağlantıyı, ardından negatif parçaya müdahaleyi azaltır. Eşit kalan ayarlarda başarılı pozitif oranı ile doğru eklenen piksel oranının harmonik ortalaması en büyük olan seçilir. Ayar ve SHA-256 değeri doğrulama öncesinde sabitlenir.

Başarı ölçütü V1 ile aynıdır. Pozitif örnekte gerçek damar pikseli geri kazanılmalı, global bağlantı kaybı düşmeli ve yanlış veya belirsiz uç bağlantısı görülmemelidir. Yanlış bağlantı, referansta farklı 8-bağlantılı bileşenlerde olan iki ucu birleştiren köprüdür. Yanlış eklenen arka plan pikseli, bu bağlantı ölçütünden ayrı sayılır. İki boyutlu maske anatomik doğruluğu kanıtlamaz ve aynı referans bileşeninin içindeki yanlış kısa yollar bu ölçütle saptanamayabilir.

Dice ve clDice tam maskede hesaplanır. [clDice, Shit ve arkadaşları](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html)

Global ve 64, 128, 256 piksel bağlantı kaybı için her örneğin onarım öncesinde sağ kalan aynı referans iskelet noktaları kullanılır. Bağlantı etiketleri tam maskeden hesaplanır. Onarımdan sonraki artış ve azalmalar aynı nokta kümesine aittir. Resmî FIVES test kümesi değerlendirme dışında tutulur.

## Önceki onarımdaki ret nedenleri

Arşivlenen deneyde V1 standart ve önceki yapısal modelin kutularıyla çalışmıştı. Aday listesindeki yön kosinüsleri ve kalınlık oranları, birleşik ret etiketini ayrı nedenlere ayırmaya izin verdi.

| Ölçüm birimi ve neden | Standart | Önceki yapısal model |
|---|---:|---:|
| İncelenen aday | 2.402 | 2.399 |
| Aday · yalnız yön uyumsuzluğu | 1.332 | 1.327 |
| Aday · yalnız kalınlık uyumsuzluğu | 29 | 29 |
| Aday · iki uyumsuzluk birlikte | 22 | 22 |
| Aday · görüntü kanıtı yetersiz | 610 | 613 |
| Aday · geçerli görüntü örneği az | 25 | 26 |
| Kutu · benzer güvenli adaylar | 28 | 28 |

Yön hesabı en yaygın aday elemesiydi. Kutu belirsizliği ve aday reddi farklı paydalara aittir. Bu arşiv sonuçları yöntem geliştirmeden önce bilinen bulgulardır. Yeni sayısal eşleştirmede her modelin V1 ve V2 çıktıları yalnız o modele ait ortak kutularda karşılaştırılır.

## Sabit ayarla doğrulama sonuçları

Dengeli ayar seçildi. Puan eşiği 0,69, aday farkı 0,09, göreli kontrast eşiği 0,36, destek eşiği 0,60 ve yarıçap çarpanı üst sınırı 0,82 olarak sabitlendi. Eğitim taramasında 144 pozitif model–parça değerlendirmesinin 42’si başarılı oldu. Eklenen piksellerin %81,6’sı referans damara denk geldi.

| Ölçüt | Standart V1 | Standart V2 | λ=8 V1 | λ=8 V2 |
|---|---:|---:|---:|---:|
| Başarılı · 708 pozitif | 167 (%23,59) | 204 (%28,81) | 167 (%23,59) | 206 (%29,10) |
| Pozitif, kutu bulundu ve onarım reddedildi | 531 | 494 | 536 | 497 |
| Pozitif, kutu bulunamadı | 10 | 10 | 5 | 5 |
| Kabul edildi ve başarısız | 0 | 0 | 0 | 0 |
| Geri kazanılan damar pikselleri | 25.137 | 26.059 | 25.138 | 26.137 |
| Eklenen arka plan pikselleri | 9.667 | 7.989 | 9.670 | 8.039 |
| Eklenen piksellerde arka plan oranı | %27,78 | %23,46 | %27,78 | %23,52 |
| Yanlış bağlantı / belirsiz bağlantı | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Gereksiz negatif onarım · 118 parça | 0 | 0 | 0 | 0 |

Pozitif parçaların tam maske ortalamaları aşağıdadır. İki modelin onarım öncesi değerleri ortak olduğu için tek sütunda gösterilmiştir.

| Ölçüt | Önce | Standart V1 | Standart V2 | λ=8 V1 | λ=8 V2 |
|---|---:|---:|---:|---:|---:|
| Dice | 0,999532 | 0,999567 | 0,999571 | 0,999567 | 0,999572 |
| clDice | 0,999663 | 0,999709 | 0,999702 | 0,999709 | 0,999702 |
| Global bağlantı kaybı | 0,04277 | 0,03316 | 0,03188 | 0,03316 | 0,03184 |
| 64 px bağlantı kaybı | 0,44585 | 0,34112 | 0,31648 | 0,34112 | 0,31590 |
| 128 px bağlantı kaybı | 0,36963 | 0,28492 | 0,26455 | 0,28492 | 0,26418 |
| 256 px bağlantı kaybı | 0,25107 | 0,19640 | 0,18540 | 0,19640 | 0,18514 |

Normal damar grubunda başarı iki modelde de 75/354’ten 100/354’e çıktı. Dallanma yakınında standart model 92/354’ten 104/354’e, λ=8 ise 92/354’ten 106/354’e yükseldi. Yüksek önem grubunda iki model 33/180’den 37/180’e çıktı. Diğer önem grubunda standart model 134/528’den 167/528’e, λ=8 modeli 134/528’den 169/528’e çıktı.

V2, standart kutularda V1’in başaramadığı 68 örneği onardı. λ=8 kutularında bu sayı 70 oldu. Her iki karşılaştırmada V1’in başarılı olduğu 31 örnek V2’de başarı ölçütünü karşılamadı. Benzer güvenli adaylar nedeniyle reddedilen kutular 28’den 44’e çıktı. Her modelde 12 eğrisel köprü kabul edildi. Eğrisel adaylar, değişken genişlik ve puan değişiklikleri birlikte değerlendirildiğinden toplam kazanımın ayrı ayrı bileşenlere dağılımı ölçülmedi.

V1’in tek doğrusal yol üretmesi aday değerlendirmesini basitleştirir. V2 bağlantı kaybını ve yanlış eklenen arka plan payını düşürdü. Yeni aday sayısı ve belirsizlik retleri arttı. clDice, onarım öncesinin üzerinde kaldı ve V1’in biraz altında ölçüldü. Görsellerde başarılı Bézier, benzer aday reddi, V1 başarılıyken V2’nin reddettiği örnek, tespit edilemeyen pozitif ve korunmuş negatif gösterilir. Bu doğrulamada kabul edilmiş başarısız köprü çıkmadı.
