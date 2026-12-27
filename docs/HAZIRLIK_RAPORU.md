# GitHub akademik teslim hazırlığı

Teslim paketi ayrı bir dizinde hazırlandı. Orijinal kaynaklar ve 17 tamamlanmış eğitim koşusu yerinde korundu. GitHub’da depo oluşturma, push veya yayınlama yapılmadı.

## Taşınabilirlik

Teslimin çalışma girişi retina.py dosyasının konumundan proje kökünü çözümler. Veri ve çıktı yolları bu köke göre belirlenir. Kullanıcı checkpoint ve onarım girdilerini komut satırından verir. Arşiv eğitim ayarlarında kişisel mutlak proje kökü yer tutucuya çevrildi. Özgün epoch CSV dosyalarının baytları ve checkpoint SHA-256 kimlikleri envanterde korundu.

Teslim kopyasında tam veri hazırlığı kayıtlı kaynak ayrımını config dizininden okur. Test veri hazırlama girişi, tarihsel checkpoint arşivini gerektirmeden özgün veri hazırlayıcısı üzerinden çalışabilir. Üretilen etiket manifesti ve veri YAML dosyası kimlikleri denetlenir. Doğrulama ve testten gelen çalışma dizinleri arşivlenmiş sonuçların dışında tutulur. Geçerli bir disk önbelleği bulunmadığında etiket sürüm bilgisi bellek içinde korunur.

Tarihsel toplu betikler araştırma sürecini belgelemek için saklandı. Arşivli eğitimin özgün dosya kimliklerine ve çalışma klasörlerine bağlı komutlar kendi tarihsel ortamlarını gerektirir. Küçük arşiv sonuçları results altında, yeni yerel çalışmalar runs altında bulunur.

## Doğrulama kapsamı

- Teslim kopyası boşluk içeren farklı bir geçici dizine taşındı ve komutlar farklı bir çalışma dizininden çağrıldı.
- Ana komut ve alt komut yardımları, zorunlu yerel girdi yokluğu, 17 koşunun sayısal kayıtları, Python sözdizimi ve yerel modül başvuruları kontrol edildi.
- 19 koordinat ve onarım birim testi çalıştırıldı. Mevcut eğitim manifestindeki ağırlık bağlama ve sabit rastgele ağırlık kimliği, taşınan koddan salt okunur girdilerle kontrol edildi.
- Kurulu ortamda pip check ve çevrimdışı dry-run kontrolü, ayrıca geçici yerel Git deposunda gitignore kuralları doğrulandı.
- Temiz bir işletim sistemi kurulumu, yeni veri üretimi, tam eğitim ve model çıkarımı bu teslim hazırlığında yapılmadı. Ham veri veya doğru checkpoint sağlanmadan bunlara bağlı komutlar çalışmaz.

## Lisans ve paket sınırı

Proje için yeni bir lisans seçilmedi. Ultralytics ve CUDA koşulları ile FIVES veri arşivinin boş lisans üstverisi [lisans notlarında](LISANSLAR.md) kayıtlıdır. Arşivde ham veri, retina görüntüsü, model checkpoint’i, sanal ortam, önbellek, kişisel mutlak yol veya kimlik bilgisi bulunmaz.

[Taşıma ve bağımlılık denetimi](tasima_kontrolleri.json) · [Eğitim envanteri](../results/training_inventory.json) · [Klasör ağacı](KLASOR_AGACI.txt) · [SHA-256 listesi](SHA256SUMS.txt)
