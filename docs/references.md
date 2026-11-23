# Kaynaklar ve model notları

## Temel çalışma

Diehl, P. U. ve Cook, M. (2015). *Unsupervised learning of digit recognition
using spike-timing-dependent plasticity*. Frontiers in Computational
Neuroscience, 9, 99.

- Makale: https://doi.org/10.3389/fncom.2015.00099
- Yazarın kod deposu: https://github.com/peter-u-diehl/stdp-mnist

## Bu uygulamanın kapsamı

Bu proje, kaynak çalışmadaki conductance-based LIF modelinin parametre ve
formülasyonlarından yararlanır; fakat makalenin tam mimarisinin veya öğrenme
sonuçlarının yeniden üretimi değildir.

- STDP ve ağırlık öğrenmesi uygulanmamıştır.
- Adaptif eşik uygulanmamıştır.
- E/I işleme nöronları rastgele atanır.
- E→I ve I→E bağlantıları olasılıksal rastgele matrislerle oluşturulur.
- Bu uygulamada E→E, I→I ve Input→I bağlantıları yoktur.
- MNIST'in 784 giriş nöronu, mevcut kodda yalnızca eksitatör popülasyona
  bağlanır.
- E/I ağının bağlantıları öğrenme boyunca değişmez.

Dolayısıyla sonuçlar makaledeki sınıflandırma doğruluğu veya öğrenme
performansıyla karşılaştırılmamalıdır.
