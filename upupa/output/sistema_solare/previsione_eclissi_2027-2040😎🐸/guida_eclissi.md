# Previsione Eclissi Solari (2027 – 2040)

Questa cartella contiene i risultati della simulazione dinamica a 13 anni del sistema Sole–Terra–Luna (perturbato dai pianeti principali) per l'individuazione e la classificazione delle eclissi solari.

---

## 1. Come funziona l'algoritmo

1. **Integrazione del moto**: il motore N-body evolve le posizioni 3D di Sole, Terra, Luna e pianeti perturbatori a partire dalle effemeridi del 1° gennaio 2027.
2. **Dimensioni apparenti dinamiche**: poiché l'orbita lunare è ellittica, la distanza Terra–Luna varia continuamente. Ad ogni passo temporale l'algoritmo calcola i raggi angolari reali nel cielo ($\alpha = \arcsin(R/d)$) e i rispettivi angoli solidi ($\Omega_L$ e $\Omega_S$).
3. **Condizione di eclissi con parallasse**: si verifica un'eclissi visibile *da almeno un punto sulla superficie terrestre* quando la Luna si trova tra Terra e Sole e la separazione angolare $\theta$ tra i centri dei due astri soddisfa:
   $$\theta < \alpha_S + \alpha_L + \alpha_{\text{parallasse}}$$
   dove $\alpha_{\text{parallasse}} \approx 57'$ tiene conto dello spostamento prospettico dovuto al raggio finito della Terra rispetto al suo centro.
4. **Classificazione**:
   * **Totale**: la fascia d'ombra centrale tocca la Terra e $\Omega_L \ge \Omega_S$ (la Luna copre il $100\%$ del disco solare).
   * **Anulare**: l'asse dell'ombra tocca la Terra ma la Luna è vicina all'apogeo ($\Omega_L < \Omega_S$), lasciando visibile un anello luminoso.
   * **Parziale**: l'ombra centrale manca la Terra e solo la penombra colpisce le alte latitudini.

---

## 2. Guida alla lettura dei grafici

### A. Grafici dei singoli eventi (`eclissi_AAAA-MM-GG_tipo.png`)

#### Pannello di sinistra: Mappa del transito nel cielo (vista geocentrica)
Rappresenta la posizione apparente della Luna rispetto al Sole (fisso al centro in $(0,0)$) vista idealmente dal **centro della Terra**, misurata in arcominuti ($1^\circ = 60'$):

* **Cerchio giallo pieno**: il disco del Sole (raggio apparente $\approx 16'$).
* **Cerchio grigio pieno**: il disco della Luna nell'istante di massimo avvicinamento al Sole.
* **Linea scura con pallini**: la traiettoria del centro della Luna durante l'evento.
* **Cerchio grigio tratteggiato grande** (raggio $\approx 89'$): rappresenta il **limite di visibilità sul globo terrestre** (somma dei raggi di Sole, Luna e parallasse terrestre). Finché il centro della Luna transita *all'interno* di questo cerchio, l'ombra o la penombra lunare colpiscono la superficie della Terra.

> **Nota sulla lettura prospettica:** Anche se nella mappa geocentrica il disco grigio della Luna non si sovrappone direttamente al disco giallo del Sole (passando ad esempio $30'\text{–}45'$ più a Nord o a Sud), l'eclissi può comunque essere **Totale** o **Anulare** per un osservatore situato a latitudini boreali o australi: spostandosi dal centro della Terra verso i poli, la prospettiva (parallasse) sposta infatti la Luna fino a $\sim 57'$, allineandola perfettamente al Sole.

#### Pannello di destra: Curva di oscuramento massimo sul globo
Mostra la percentuale massima di angolo solido solare oscurato vista dall'osservatore terrestre meglio posizionato in quell'istante:
* **Profilo piatto in cima ("plateau")**: tipico delle eclissi *Totali* ($100\%$) o *Anulari* ($< 100\%$). Indica le ore durante le quali l'ombra centrale attraversa la Terra da Ovest a Est mantenendo un allineamento perfetto lungo la fascia di centralità.
* **Profilo a campana appuntita**: tipico delle eclissi *Parziali*, in cui i due dischi non arrivano mai a sovrapporsi completamente nemmeno dal punto più favorevole del globo.

---

### B. Grafici riassuntivi e report testuale

* **`Previsione_Eclissi_10_Anni.png`**: timeline decennale delle eclissi. Mostra il raggruppamento periodico ogni $\sim 5.7\text{ mesi}$ (**stagioni delle eclissi**), corrispondente ai passaggi del Sole vicino ai nodi dell'orbita lunare.
* **`Rapporto_Angoli_Solidi_Eclissi.png`**: andamento nel tempo del rapporto $\Omega_{\text{Luna}} / \Omega_{\text{Sole}}$. I punti sopra la soglia tratteggiata ($= 1$) corrispondono a configurazioni in cui la Luna appare più grande del Sole (eclissi *Totali*), quelli sotto a configurazioni in cui appare più piccola (eclissi *Anulari*).
* **`risultati_eclissi_2027-2037.txt`**: tabella riepilogativa con data e ora UTC del picco, tipologia, percentuale massima di oscuramento, rapporto degli angoli solidi, separazione geocentrica minima e durata complessiva sul globo.