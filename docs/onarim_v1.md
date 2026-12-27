# Görüntü kanıtıyla güvenli damar köprüsü

## Girdi ve deney düzeni

Onarım fonksiyonu yalnız orijinal renkli fundus fotoğrafını, bozulmuş ikili maskeyi ve YOLO kutularını alır. Kutular doğrulama parçalarında 512 × 512 çözünürlükte, güven eşiği 0,25 ile üretilir ve parça başlangıcı eklenerek 2048 × 2048 koordinatlarına taşınır. Arşivlenmiş bozulmuş maske kanalı, veri hazırlama sırasında referans maskenin ilgili parçasına yerleştirilir. Bu işlemin tam maskede önceki deneyde kayıtlı silinme sayısını verdiği doğrulanır. Referans maske ve gerçek kesi merkezi onarım fonksiyonuna aktarılmaz.

Onarım ve global değerlendirme tam boyutta yapılır. Tespit aşamasının görüş alanı 512 × 512 parçayla sınırlıdır. Deney her parçada tespit edilen bir kontrollü kesiyi veya bir negatif bölgeyi ölçer. Modelin tüm fundus üzerinde tarama davranışı ve doğal damar kesintilerine genelleme bu deneyin kapsamı dışındadır.

## Adayların kurulması

1. Tahmin kutusu, kutunun uzun kenarına bağlı olarak 14–38 piksel genişletilir. İskelet çıkarımı için fazladan 24 piksel bağlam alınır. Zhang–Suen iskeletinde 8-komşuluk derecesi bir olan uçlar kullanılır. Kırpma sınırına yakın uçlar elenir.
2. Her uçtan damar içine doğru en fazla 16 iskelet adımı izlenir. Yerel yön, iç izleğin ortalamasından uca bakan birim vektördür. Yarıçap, iç iz boyunca Öklid uzaklık dönüşümünün medyanından yarım piksel çıkarılarak tahmin edilir ve alt sınırı 1 pikseldir.
3. Uç çiftleri doğrusal orta çizgiyle bağlanır. Her ucun dışa bakan yönü ile bağlantının ilgili yönü arasındaki kosinüs en az 0,30 olmalıdır. Küçük ve büyük yarıçap oranı en az 0,45 olmalıdır. İzin verilen mesafe kutu köşegeninden hesaplanır ve 82 pikseli aşamaz. Orta çizginin bozulmuş maskede boş kalan bölümü tahmin kutusunu veya 3 piksellik toleransını kesmelidir.
4. Önerilen köprü, uçların yarıçapları arasında doğrusal geçişle boyanır. Çizim yarıçapı yerel yarıçap tahmininin 0,82 katıdır ve en az 1 pikseldir. Eklenecek pikseller genişletilmiş bölge içinde kalmalı, tek bir 8-bağlantılı küme olmalı ve belirlenen alan üst sınırını aşmamalıdır. Tam bozulmuş maskenin bileşen etiketleri, köprünün iki ayrı bileşene değdiğini ve üçüncü bir bileşene değmediğini doğrular. Uçlardan uzakta mevcut damara temas da reddedilir.

## Görüntü kanıtı ve puan

Fotoğrafın yeşil kanalında bir damar konumu için kontrast, iki yandaki maske dışı parlaklıkların ortalamasından orta çizgi parlaklığı çıkarılarak ölçülür. Yan örnekler yerel yarıçapın 1,65 katı artı 2 piksel uzaklıktadır. Mevcut uç izlerinden medyan \(K_v\), boşluktaki orta çizgiden medyan \(K_g\) elde edilir. Görüntü kanıtı, \(R=K_g/\max(1,K_v)\) ile göreli kontrasta ve \(K\geq\max(2,0{,}20K_v)\) koşulunu sağlayan boşluk örneklerinin oranı \(F\) ile sürekliliğe dayanır. Geçerli yan örneklerin sayısı ve hem mevcut damar hem de boşluk kontrastı için alt sınırlar vardır.

Aday puanı

\[
Q=0{,}30\,A+0{,}12\,T+0{,}10(1-d/d_{\max})
  +0{,}34(0{,}60\,\mathrm{clip}(R,0,1)+0{,}40\,F)+0{,}14\,B
\]

biçimindedir. \(A\) iki yön kosinüsünün ortalaması, \(T\) kalınlık oranı, \(d\) uç mesafesi ve \(B\) tahmin kutusunun tolerans bölgesine düşen boşluk orta çizgisi oranıdır. Puan bir olasılık kalibrasyonu değildir. Görüntü ve temas koşulları geçtikten sonra en yüksek puan eşiği aşmalı, ikinci uygun adaydan yeterince ayrılmalıdır. Kabul edilen köprü yalnızca yeni pikseller ekler.

## Parametre sabitleme ve değerlendirme

Üç önceden tanımlı ayar, seed 42 ile belirlenen sekiz eğitim kaynağında ve iki modelin kutularında ortak olarak sınanır. Sıralama önce yanlış veya belirsiz bağlantıları, sonra negatiflerdeki onarımı en aza indirir. Kalan ayarlarda geri kazanılan damar pikseli eksi 1,5 kat yanlış arka plan pikseli değeri en yüksek olan seçilir. Eşitlikte daha sıkı ayar önce gelir. Seçim doğrulama görüntülerine geçmeden kaydedilir.

- Dice, iki maskenin piksel örtüşmesini ölçer. clDice, tahmin iskeletinin referans maskede ve referans iskeletinin tahmin maskesinde kalan oranlarının harmonik ortalamasıdır. [Shit ve ark., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html)
- Bileşen, uç ve gruplanmış dallanma bölgesi hataları, referans sayısından mutlak farktır. Bağlantı kaybında referans iskeletinin bozulmuş maskede sağ kalan aynı noktaları hem önce hem sonra kullanılır. Global ve gerçek kesi merkezi çevresindeki 64, 128 ve 256 piksel diskleri değerlendirilir. Etiketler tam maskelerden hesaplanır. Negatiflerde gerçek kesi merkezi bulunmadığı için yerel değerler tanımsızdır.
- İki uç referansta farklı 8-bağlantılı bileşenlerdeyse kabul edilen köprü yanlış bağlantı olarak sayılır. Bir uç referans damarının dışında kalıyorsa bağlantı belirsiz olarak ayrı sayılır. Yanlış piksel, eklenen arka plan pikselidir. Yanlış bağlantı ölçütü, aynı referans bileşeni içindeki yanlış kısa yolları ve anatomik damar kesişimlerini ayırt edemez.
- Pozitif örnekte kabul ve gerçek piksel kazanımı ile birlikte global bağlantı kaybının düşmesi ve yanlış veya belirsiz bağlantı olmaması başarıdır. Kabul olup ölçüt karşılanmazsa başarısızlık, kutu olup kabul yoksa ret, kutu hiç yoksa tespit yok sayılır. Negatiflerde kabul edilen müdahale gereksiz onarımdır.

İki boyutlu maske ile anatomik bağlantı doğruluğu kesin olarak doğrulanamaz. Alt grup ve ortalamalar aynı kaynağın türevlerini içerir. Resmî test bölümü kullanılmamıştır.

## Doğrulama sonuçları

Sıkı ayar eğitim taramasında seçildi. Asgari puan 0,74, aday farkı 0,12, göreli kontrast 0,50 ve örnek desteği 0,68 idi. Her model 826 doğrulama parçasında 707 kutu üretti. Ölçümler 708 pozitif üzerindeki aşağıdaki sonuçları verdi.

| Ölçüt | Onarım öncesi | Standart YOLO sonrası | Yapısal YOLO sonrası |
|---|---:|---:|---:|
| Dice | 0,999532 | 0,999567 | 0,999567 |
| clDice | 0,999663 | 0,999709 | 0,999709 |
| Bileşen sayısı hatası | 1,000 | 0,764 | 0,767 |
| Uç sayısı hatası | 3,226 | 2,737 | 2,743 |
| Dallanma adayı sayısı hatası | 1,249 | 1,232 | 1,232 |
| Global bağlantı kaybı | 0,04277 | 0,03316 | 0,03327 |
| 64 px bağlantı kaybı | 0,44585 | 0,34112 | 0,34254 |
| 128 px bağlantı kaybı | 0,36963 | 0,28492 | 0,28595 |
| 256 px bağlantı kaybı | 0,25107 | 0,19640 | 0,19720 |

Standart ve yapısal model sırasıyla 167 ve 165 başarılı örnek verdi. Bunların 75 ve 73'ü normal damar, her ikisinde 92'si dallanma yakınıydı. Kabul edilip başarı ölçütünü karşılamayan örnek gözlenmedi. Kutusu olup hiç kabul edilmeyen pozitif sayısı 531 ve 539, pozitif olup kutu bulunmayan örnek sayısı 10 ve 4 idi. Geri kazanılan damar pikseli 25.137 ve 24.952, yanlış eklenen arka plan pikseli 9.667 ve 9.522 oldu. İki modelde de farklı referans bileşenlerini birleştiren köprü, belirsiz bağlantı ve 118 negatif örnekte gereksiz ekleme gözlenmedi.

Benzer güvenli adaylar her modelde 28 kutunun reddine neden oldu. En sık aday eleme nedenleri yön veya kalınlık uyumsuzluğu ve yetersiz görüntü kanıtıydı. Tam maskede silinen pay küçük olduğundan Dice ve clDice zaten 1'e yakındır. Bağlantı kaybındaki azalma buna göre daha belirgindir. Yapısal modelin daha az sayıda kutusuz pozitif bırakması, ortak güvenlik filtresi sonrasında daha fazla onarıma dönüşmedi.
