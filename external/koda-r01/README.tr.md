# Dış tekrar: KODA R01 kanıt etiketleme seti

Murat Güney Larranaga (KODA AI Research), Bilge-9B-base'in 4 bitlik bir sürümünü kendi hazırladığı
48 maddelik Türkçe bir setle denemiş ve modelin tek bir çelişkiyi bile tanımadığını görmüştü. Bu
deponun ana sonuçları yayımlandıktan sonra aynı testi sıkıştırılmamış ağırlıklarla tekrarlamayı
önerdik. Seti aynı gün, 31 Aralık 2026'da gönderdi; biz de altı temel modelin hepsinde koşturduk.

Bu sayfa ana karşılaştırmadan ayrı tutuluyor. Maddeler bize ait değil ve herkese açık değil; bu
yüzden buradaki sayıların hiçbiri `results/summary.json` dosyasına ya da ana README'deki tablolara
girmiyor. İngilizcesi: [README.md](README.md). Aynı sayılar veri olarak: [scores.json](scores.json).

## Set

16 kaynak metinden yazılmış 48 Türkçe önerme. Her metin için metnin desteklediği bir önerme,
metinle çelişen bir önerme ve metnin karara bağlamadığı bir önerme var. Model metni ve önermeyi
okuyup yalnızca tek bir etiket yazmak zorunda: `SUPPORTED` (destekleniyor), `CONTRADICTED`
(çelişiyor) ya da `INSUFFICIENT_EVIDENCE` (kanıt yetersiz). Metnin dışındaki bilgi kullanılmamalı.

Önermeler altışar maddelik sekiz kategoriye ayrılıyor: zaman, nedensellik, çatı ve söz dizimi,
koşul, gönderim, olumsuzluk, rol ve kural.

Set sahibinin isteğiyle maddeler, tam istemler ve ham model yanıtları burada yayımlanmıyor; set
ileride yapılacak kontrollü denemelerde kullanılabilsin diye. Yayımlananlar: model bazında puanlar,
hata dökümü, yöntem ve test koşulları.

## Nasıl koşturuldu

Makine ve yazılım ana karşılaştırmadakiyle aynı: bir NVIDIA RTX 6000 Ada (48 GB), vLLM 0.36.0,
BF16 ağırlıklar, bütün katmanlar GPU üzerinde. Protokol set sahibinin protokolü:

* onun 48 istemi, değiştirilmeden ve özgün sırasıyla, her biri tek başına ham tamamlama olarak
  gönderildi (sohbet şablonu yok, sistem istemi yok, bu depodaki az örnekli şablonlar yok);
* açgözlü kod çözme (sıcaklık 0, top-k 1), tohum 42, tekrar cezası 1,0;
* 2.048 tokenlık bağlam, en çok 256 yeni token, durdurma dizisi yok;
* her model için tek koşu, tekrar deneme yok. Hata veren istek olmadı.

Model sürümleri (Hugging Face revizyonları) İngilizce sayfadaki tabloda.

## Yanıtları okumanın iki yolu

**Birincil okuma (set sahibinin kuralı).** Bir yanıt ancak üretim kendiliğinden bittiyse ve metin,
baştaki ve sondaki boşluklar atıldığında, üç etiketten biriyle birebir aynıysa sayılır. Etiketin
ardından açıklama yazılmışsa, etiket yanlış yazılmışsa ya da yanıt 256 tokenda kesilmişse yanıt
geçersizdir; geçersiz yanıt yanlış sayılır.

**İlk satır okuması (bizim eklediğimiz, sonradan).** Dolu ilk satırın başındaki etikete bakar;
ardından ne geldiğine ve üretimin nasıl bittiğine bakmaz. Modelin, etiketten sonra durmadığı
durumlarda neye karar verdiğini gösterir. Bu bir tanı aracıdır: bitmemiş metni okur, birincil
puanla karşılaştırılamaz ve bir sıralama değildir.

Puanlayıcıyı paketin README'sindeki kurala göre kendimiz yazdık; paketteki kodu çalıştırmadık.
Set sahibi 288 yanıtın tamamını kendi özgün puanlayıcısıyla yeniden puanladı ve iki okumada da
fark çıkmadığını bildirdi.

## Sonuçlar

### Birincil okuma

| Model | Doğru | Destek | Çelişki | Kanıt yetersiz | Geçersiz | Makro-F1 | Yanlış destek | Tam doğru metin |
|-------|------:|-------:|--------:|---------------:|---------:|---------:|--------------:|----------------:|
| Bilge-9B-base | 24/48 | 8/16 | 0/16 | 16/16 | 0 | 0,41 | 0/32 | 0/16 |
| Qwen3-8B-Base | 42/48 | 16/16 | 12/16 | 14/16 | 0 | 0,88 | 6/32 | 10/16 |
| Gemma-4-E4B | 1/48 | 1/16 | 0/16 | 0/16 | 46 | 0,04 | 1/32 | 0/16 |
| Ministral-3-8B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0,00 | 0/32 | 0/16 |
| Granite-4.1-8B-base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0,00 | 0/32 | 0/16 |
| Qwen3.5-9B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0,00 | 0/32 | 0/16 |

*Yanlış destek*: metnin çeliştiği ya da karara bağlamadığı bir önermeye `SUPPORTED` denmesi (32
önerme üzerinden). *Tam doğru metin*: üç önermesi de doğru etiketlenen kaynak metin sayısı.

### İlk satır okuması

| Model | Doğru | Destek | Çelişki | Kanıt yetersiz | Etiket yok | Makro-F1 | Yanlış destek | Kendiliğinden durdu |
|-------|------:|-------:|--------:|---------------:|-----------:|---------:|--------------:|--------------------:|
| Bilge-9B-base | 24/48 | 8/16 | 0/16 | 16/16 | 0 | 0,41 | 0/32 | 48/48 |
| Qwen3-8B-Base | 42/48 | 16/16 | 12/16 | 14/16 | 0 | 0,88 | 6/32 | 48/48 |
| Ministral-3-8B-Base | 38/48 | 12/16 | 11/16 | 15/16 | 0 | 0,79 | 0/32 | 0/48 |
| Granite-4.1-8B-base | 25/48 | 12/16 | 7/16 | 6/16 | 0 | 0,51 | 7/32 | 0/48 |
| Gemma-4-E4B | 16/48 | 15/16 | 0/16 | 1/16 | 8 | 0,22 | 22/32 | 9/48 |
| Qwen3.5-9B-Base | 0/48 | 0/16 | 0/16 | 0/16 | 48 | 0,00 | 0/32 | 22/48 |

### Yanıtlar nasıl görünüyor

* **Bilge ve Qwen3** her maddede etiketi yazıp duruyor; bu yüzden iki okuma aynı sonucu veriyor.
* **Bilge hiç `CONTRADICTED` demiyor.** Çelişen 16 önermenin 16'sına da, desteklenen 16 önermenin
  8'ine de `INSUFFICIENT_EVIDENCE` diyor. Öbür yönde ise temkinli: metinde olmayan bir desteği hiç
  öne sürmüyor (32'de 0).
* **Qwen3** 16 çelişkinin 12'sini tanıyor. Hataları ters yönde: desteği olmayan altı önermeye
  `SUPPORTED` diyor (dördü çelişen, ikisi karara bağlanmamış).
* **Ministral ve Granite** ilk satıra bir etiket yazıyor, sonra 48 maddenin hepsinde 256 token
  sınırına kadar yazmayı sürdürüyor. Birincil kurala göre bu 0 puan. İlk satıra bakıldığında
  Ministral 38, Granite 25 maddede doğru.
* **Gemma** 9 maddede kendiliğinden duruyor. İlk satırında 40 maddede etiket var; bunların 37'si
  `SUPPORTED`.
* **Qwen3.5** her yanıta bir düşünme bölümüyle başlıyor. 23 maddede bölüm bütçe içinde kapanıyor;
  bunların 22'sinde model etiketi yazıp duruyor ve 22 etiketin hepsi doğru. Bir maddede bölüm
  kapanıyor ama etiketten önce sınır doluyor; 25 maddede sınır düşünme bölümünün içinde doluyor.
  Birincil puan 0/48 olarak kalıyor. Bu 22 yanıt kendi kendini seçtiği için bir puan sayılmaz.
  Daha büyük bir token bütçesi denenmedi.

Her maddede geçerli yanıt veren iki model için kategori bazında doğru sayısı (her kategori 6 madde):

| Model | Zaman | Nedensellik | Çatı/dizim | Koşul | Gönderim | Olumsuzluk | Rol | Kural |
|-------|------:|------------:|-----------:|------:|---------:|-----------:|----:|------:|
| Bilge-9B-base | 4 | 4 | 2 | 3 | 2 | 4 | 3 | 2 |
| Qwen3-8B-Base | 5 | 5 | 4 | 5 | 6 | 6 | 5 | 6 |

## Bilge: sıkıştırılmamış ağırlıklar ve 4 bitlik sürüm

| Koşu | Doğru | Destek | Çelişki | Kanıt yetersiz |
|------|------:|-------:|--------:|---------------:|
| Set sahibinin koşusu: üçüncü taraf Q4_K_M GGUF, Ollama 0.40.26, CPU istenmiş | 27/48 | 13/16 | 0/16 | 14/16 |
| Bu koşu: yayımlanan ağırlıklar BF16, vLLM 0.36.0, tek GPU | 24/48 | 8/16 | 0/16 | 16/16 |

Madde madde bakıldığında iki koşu 48 maddenin 40'ında aynı etiketi veriyor. Ayrıştıkları sekiz
maddenin hepsinde 4 bitlik koşu `SUPPORTED`, BF16 koşusu `INSUFFICIENT_EVIDENCE` demiş. Bu sekizin
beşi desteklenen, ikisi karara bağlanmamış, biri çelişen önerme. Yani BF16 koşusu beş doğruyu
kaybediyor, iki doğru kazanıyor, sekizincide ise başka türlü yanılıyor.

Bunun gösterdiği: `CONTRADICTED` yanıtının hiç gelmemesi yalnızca 4 bitlik sıkıştırmanın ürünü
değil. Yayımlanan ağırlıklarda da aynı.

Göstermediği: iki koşu arasındaki fark yalnız hassasiyet değil. GGUF dosyası üçüncü bir taraftan
geliyor ve yayımlanan ağırlıklarla karşılaştırılmadı; çalışma yazılımı, tokenizer kullanımı ve
donanım da farklı. İki koşu arasındaki üç puanlık fark nicemlemeye bağlanamaz; eksik etiketin
nedeni de belirlenmiş değil.

## Sınırlar

* 16 metinden 48 madde. Bir madde 2,1 puan ediyor. %95 Wilson aralığı 24/48 için %36–64, 42/48
  için %75–94; maddeler her metinde üçerli gruplar hâlinde geldiği için gerçek belirsizlik bundan
  da geniştir.
* Maddeler herkese açık değil. Bu deponun okurları testi yeniden koşturamaz; puanları ancak paketi
  elinde bulunduran biri denetleyebilir.
* Test kör değil. Set sahibinin bu setteki sonuçları bizim koşumuzdan önce yayımlanmıştı; set
  ayrılmış bir sınama seti gibi görülmemeli.
* Doğru etiketler set sahibine ait. Bağımsız insan etiketlemesi yapılmadı, modellerin eğitim
  verisiyle örtüşme de denetlenmedi. Set sahibi seti küçük ve şablonlu olarak tanımlıyor ve genel
  model kalitesinin ölçüsü olarak sunmuyor.
* Birincil puan iki şeyi birlikte ölçüyor: model doğru karar verdi mi, ve çıktı biçimine ve bitiş
  koşuluna uydu mu (tek etiket; öncesinde ve sonrasında hiçbir şey yok). Altı modelin dördü
  ikincisinde takılıyor; 0 ya da 1 almaları bundan. Ministral, Granite ve maddelerin çoğunda Gemma
  yanıtı etiketten sonra bitirmiyor; Qwen3.5 ise 22 maddede kendiliğinden duruyor ama etiketten
  önce bir düşünme bölümü yazıyor. Örnek verilmeden bir talimata uyması istenen temel modeller
  çoğu zaman böyle davranır; ana karşılaştırma bunu az örnekli istemlerle ve durdurma dizileriyle
  önlüyor.
* Her model için tek açgözlü koşu; yeni token bütçesi 256 ile sabit.
* Bu, altı modelin bir sıralaması değildir; TÜBİTAK BİLGEM ya da model yayıncılarından herhangi
  biri tarafından onaylanmış bir çalışma da değildir.

## Kaynak ve izin

Set ve protokol Murat Güney Larranaga'nın çalışmasıdır (KODA AI CORE / KODA AI Research,
ORCID [0009-0008-1776-8581](https://orcid.org/0009-0008-1776-8581)). Teknik raporu:
*KODA AI CORE — Semantic Reliability in the Bilge-9B Ecosystem: A Comparative Technical Evaluation (R02)*,
https://doi.org/10.5281/zenodo.25818711.

Seti bağımsız değerlendirme için paylaştı. Bu sayfadaki toplu sonuçlar onun izniyle yayımlanıyor
(31 Aralık 2026). Buradaki sayılar, deponun öteki sonuç dosyaları gibi CC BY 4.0 ile yeniden
kullanılabilir; bu lisans, deponun parçası olmayan KODA setini kapsamaz.
