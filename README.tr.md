# bilge-llm-benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25836109.svg)](https://doi.org/10.5281/zenodo.25836109)

TÜBİTAK BİLGEM'in Aralık 2026'da yayımladığı Türkçe temel model Bilge-9B-base'in, aynı büyüklükteki
(8–9 milyar parametre) beş açık temel modelle Türkçe ve İngilizce karşılaştırması. Altı model de aynı
GPU'da, aynı sunucu yazılımı, aynı istemler ve aynı kod çözme ayarlarıyla ölçüldü. Depoda kodun tamamı,
modellerin verdiği bütün cevaplar, hakem kararları ve puanlar var.

Karşılaştırma temel modelle temel model arasındadır: altısından hiçbiri sohbet sürümü ya da ince ayarlı
sürüm değildir.

Grafikli tam yazı: [Türkçe](https://huntayazerturk.com/tr/guides/bilge-9b-base-benchmark-2026) ·
[İngilizce](https://huntayazerturk.com/guides/bilge-9b-base-benchmark-2026). Kod, dosya adları ve ayrıntılı
açıklamalar İngilizcedir: [README.md](README.md)

## Ne ölçüldü

| Test | Veri | Madde | Ölçüt |
|------|------|-------|-------|
| Token maliyeti | XQuAD paragraf ve soruları, GSM8K problem ve çözümleri (TR ve EN eşli) | 240 + 1.190 + 1.319 | kelime başına token, TR/EN token oranı |
| Kapalı kitap soru-cevap | MKQA, sabit rastgele örnek | 500 | tam eşleşme, F1, hakem doğruluğu |
| Açık uçlu soru-cevap | Bu çalışma için yazılmış 30 soru | 30 | kör hakem puanı, 1–5 |
| Matematik | GSM8K testi ve BİLGEM'in Türkçe çevirisi | 1.319 | son cevabın doğruluğu |
| Bağlamdan cevap | XQuAD, doğru paragraf istemde | 1.171 | tam eşleşme, F1, hakem doğruluğu |
| RAG | 8.240 Türkçe paragraf üzerinde XQuAD soruları, Türkçe ve İngilizce | 1.171 | tam eşleşme, F1, hakem doğruluğu |
| Standart benchmarklar | ARC-Challenge, PIQA, HellaSwag, GSM8K, Belebele, XNLI, XCOPA, TurkishMMLU, INCLUDE, Global-MMLU | tam test kümeleri | doğruluk (lm-evaluation-harness) |
| Hız | yukarıdaki istemler; ham hız için sabit 256 tokenlık çıktı | görev başına 100 | ilk token süresi, token/sn, token başına enerji |

Altı model de temel modeldir; bütün görevler sohbet olarak değil, az örnekli metin tamamlama olarak
soruldu. Sonuçlar bu modellerin sohbet veya talimat için ince ayarlanmış sürümleri hakkında bir şey söylemez.

## Kısaca sonuçlar

| | Bilge-9B | Qwen3-8B | Qwen3.5-9B | Gemma-4-E4B | Ministral-3-8B | Granite-4.1-8B |
|---|---|---|---|---|---|---|
| Türkçe kelime başına token | **1,46** | 2,57 | 2,29 | 2,17 | 2,34 | 2,95 |
| İngilizce kelime başına token | 1,28 | 1,36 | 1,35 | 1,33 | 1,36 | 1,32 |
| Kapalı kitap, F1 (TR / EN) | 27,9 / 29,6 | 32,5 / 43,7 | 31,0 / 38,4 | 36,1 / 42,8 | 37,1 / 44,9 | 33,1 / 54,0 |
| Açık uçlu, hakem puanı 1–5 (TR / EN) | 3,47 / 3,27 | 2,73 / 3,97 | 3,43 / 4,20 | 2,63 / 3,37 | 2,90 / 3,90 | 1,83 / 4,07 |
| Matematik, GSM8K doğruluk % (TR / EN) | 56,4 / 48,4 | 74,4 / 84,8 | 75,4 / 87,5 | 48,1 / 54,0 | 70,2 / 78,8 | 58,1 / 75,5 |
| Bağlamdan cevap, F1 (TR / EN) | 69,3 / 80,6 | 73,7 / 83,7 | 74,5 / 80,2 | 68,0 / 83,3 | 71,5 / 83,6 | 68,1 / 86,7 |
| Türkçe belgelerde RAG, F1 (TR / EN soru) | 57,3 / 46,3 | 62,4 / 52,0 | 65,0 / 64,0 | 58,4 / 58,9 | 59,9 / 59,1 | 56,2 / 51,3 |
| 32 eş zamanlı istekte hız, token/sn | 1.352 | 1.463 | 995 | 2.163 | 1.442 | 1.320 |
| Aynı hız, Türkçe kelime/sn | 924 | 569 | 435 | 999 | 618 | 447 |

Sayıların söylediği:

* **Tokenizer.** Bilge'nin tokenizer'ı, altı model içinde Türkçe metni İngilizce çevirisinden daha az
  tokenla kodlayan tek tokenizer'dır (0,93 katı). Diğer beşinde Türkçe 1,34 ile 1,84 kat token tutar.
* **Türkçe serbest metin.** Açık uçlu Türkçe sorularda Bilge, Qwen3.5 ile birlikte ilk sıradadır
  (3,47 ve 3,43). İngilizcede en düşük puanı alır (3,27): Gemma-4-E4B ile aynı düzeyde, diğer dört
  modelin belirgin biçimde gerisindedir.
* **Ezberden bilgi.** Kapalı kitap sorularda Bilge iki dilde de son sıradadır.
* **Matematik.** Bilge Türkçe problemlerin %56'sını çözer; iki Qwen modeli %74–75'ini. Türkçede
  İngilizceden daha iyi olan tek modeldir.
* **Verilen metinden cevap.** Paragraf istemde verildiğinde altı model Türkçede birbirine yakındır
  (F1 68,0–74,5). RAG'da Bilge alt yarıdadır; soru İngilizce, belgeler Türkçe olduğunda son sıraya düşer.
  Aynı Türkçe istemi %32–47 daha az tokenla okur.
* **Standart benchmarklar.** Türkçe görevlerde Bilge sağduyu görevlerinde (PIQA, HellaSwag, XCOPA) ilk
  ikidedir, sınav tipi bilgi görevlerinde beşincidir; en büyük açık TurkishMMLU'dadır (en iyi modelin
  67,3'üne karşı 35,7). İki dilde de bulunan altı benchmarkın ortalamasında Türkçesi ile İngilizcesi
  aynı düzeydedir; diğer beş model Türkçede 10–16 puan kaybeder.
* **Hız.** Token hızında Bilge grubun ortasındadır. Türkçeyi daha az tokenla yazdığı için, saniyede
  ürettiği Türkçe kelime sayısında Gemma-4-E4B'nin hemen ardından ikincidir.

Güven aralıkları, eşli anlamlılık testleri ve hakemler arası uyum `results/summary.json` dosyasındadır;
`python -m bench.report.tables` bunları tablo olarak basar.

## Dış tekrar

Yayından sonra KODA AI Research'ün 48 maddelik Türkçe kanıt etiketleme seti aynı altı modelde
koşturuldu. Bilge-9B-base, metinle çelişen 16 önermenin hiçbirine "çelişiyor" demiyor; bu, set
sahibinin ilk denediği 4 bitlik sürümde olduğu gibi sıkıştırılmamış ağırlıklarda da böyle.
Qwen3-8B-Base 16'da 12 yapıyor. Maddeler herkese açık olmadığı için bu puanlar yukarıdaki tablolara
girmiyor, ayrı bir sayfada duruyor: [external/koda-r01](external/koda-r01/README.tr.md).

## Sınırlar

* Her model açgözlü kod çözme ve sabit tohumla bir kez koşturuldu. Güven aralıkları madde örneklemesini
  kapsar; istem veya tohum değişkenliğini kapsamaz. Sunucu istekleri toplu işlediği için açgözlü kod çözme
  birebir tekrarlanabilir değildir: Ministral'in 5 örnekli GSM8K ölçümü aynı ayarlarla tekrarlandığında
  sonuç 0,5–0,6 puan oynadı.
* Altı model de açgözlü kod çözmeyle, kendi varsayılan örnekleme ayarları kapatılarak çalıştırıldı.
  Bilge'nin varsayılanlarında tekrar cezası (1,1) vardır; bir model, yayıncısının önerdiği ayarlarla daha
  iyi sonuç verebilir.
* XQuAD, ARC, PIQA, HellaSwag ve GSM8K'nın Türkçeleri İngilizceden çeviridir.
* Açık uçlu set 30 sorudur, sorular yapay zekâ yardımıyla hazırlanmıştır ve cevapları, hangi modelin
  yazdığını görmeyen bir hakem model (Claude Opus 5.5) puanlamıştır. İkinci bir kör okuma ve iki model
  üzerindeki ikinci hakem bununla uyumludur (r = 0,91); insan değerlendirmesi yapılmadı.
* Örneksiz ARC-Challenge-TR puanlarımız BİLGEM'in model kartındaki değerlerin yaklaşık on puan altındadır.
  Fark değerlendirme ayarından geliyor: 25 örnekle ve uzunluğa göre normalize edilmiş doğrulukla Qwen3 için
  52,9 (model kartında 52,9), Bilge için 54,9 (model kartında 54,4) elde ediyoruz. Ana tablolarda altı model
  için de aynı olan örneksiz ayar korunmuştur.
* Hız değerleri tek GPU, vLLM 0.36.0 ve BF16 ağırlıklar için geçerlidir. Enerji yalnızca GPU gücüdür.
* Kod üretimi, uzun bağlam, çok turlu diyalog, araç kullanımı ve güvenlik davranışı ölçülmedi.

## Test makinesi

Bir NVIDIA RTX 6000 Ada (48 GB), Intel Core i9-14900KF, 125 GB RAM, Ubuntu 24.04, NVIDIA sürücüsü
620.85.02, vLLM 0.36.0, lm-evaluation-harness 0.4.13. Ölçümler 30–31 Aralık 2026'da yapıldı.

## Tekrar üretmek için

Adımlar [README.md](README.md) dosyasının "Reproduce" bölümündedir. Bilge erişim onaylı bir modeldir:
önce Hugging Face'te lisansını kabul etmek, sonra kendi erişim anahtarınızla giriş yapmak gerekir.

## Lisans ve atıf

Kod MIT lisanslıdır (`LICENSE`). Bu çalışmanın ürettiği sonuç dosyaları (model cevapları, puanlar, hakem
kararları) CC BY 4.0 ile yeniden kullanılabilir; üçüncü taraf veri setlerinden gelen metinler kendi
lisanslarını korur (`NOTICE.md`). Model cevapları makine çıktısıdır; modelleri yayımlayan kurumların
açıklaması değildir.

Depo Zenodo'da arşivlidir: https://doi.org/10.5281/zenodo.25836109 (bütün sürümler; her zaman en son sürüme gider).
Yayın anındaki hâli olan v1.0.0: https://doi.org/10.5281/zenodo.25836110.

Atıf için `CITATION.cff` dosyasını kullanabilirsiniz. Hata bulursanız dosya adı ve madde numarasıyla
bir issue açmanız yeterli.
