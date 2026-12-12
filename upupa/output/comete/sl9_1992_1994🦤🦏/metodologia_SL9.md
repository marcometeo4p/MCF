# Metodologia e Modello Fisico: Simulazione della Cometa Shoemaker–Levy 9 (1992–1994)

Questo documento descrive l'impostazione fisica, le ipotesi adottate e l'architettura numerica della simulazione dinamica della cometa **D/1993 F2 (Shoemaker–Levy 9)**, dalla disgregazione mareale presso Giove nel luglio 1992 fino agli impatti sequenziali del luglio 1994.

---

## 1. Modello Dinamico e Sistema di Riferimento

La dinamica è formulata come un problema gravitazionale ad $N$-corpi in regime newtoniano classico nel sistema di riferimento inerziale baricentrico del Sistema Solare (piano dell'eclittica J2000). L'equazione del moto per ciascun corpo $i$ soggetto all'attrazione gravitazionale mutua è:

$$\ddot{\mathbf{r}}_i = \sum_{j \neq i} G \frac{m_j}{\|\mathbf{r}_j - \mathbf{r}_i\|^3} (\mathbf{r}_j - \mathbf{r}_i)$$

Il sistema include il **Sole**, i principali corpi perturbatori (**Terra**, **Marte**, **Giove** e **Saturno**) e il corpo cometario. L'inclusione esplicita del Sole e di Saturno è fisicamente essenziale: la cometa, catturata in un'orbita giovecentrica altamente eccentrica ($e > 0.99$) con apogiovio a circa $0.33\text{ UA}$, subisce all'apocentro forti **perturbazioni mareali solari** che modificano il momento angolare specifico e riducono il successivo perigiovio al di sotto del raggio equatoriale di Giove.

---

## 2. Integrazione Numerica

Le equazioni differenziali ordinarie del secondo ordine sono ridotte a un sistema del primo ordine di dimensione $6N$ nello spazio delle fasi $(\mathbf{r}, \mathbf{v})$ e integrate tramite l'algoritmo adattivo esplicito di Runge–Kutta dell'8° ordine **DOP853** (Dormand–Prince).

* **Gestione delle scale dinamiche**: la natura adattiva del passo interno consente di risolvere con elevata accuratezza sia i lunghi archi orbitali a bassa accelerazione presso l'apogiovio, sia le brusche variazioni di gradiente gravitazionale durante i passaggi ravvicinati al perigiovio, mantenendo l'errore locale controllato tramite tolleranze relative e assolute strette (`rtol` $= 10^{-11}$, `atol` $= 10^{-5}\text{ m}$).
* **Campionamento**: lo stato del sistema viene campionato su una griglia temporale uniforme con passo $\Delta t = 30\text{ minuti}$, sufficiente a risolvere la cinematica dell'attraversamento del limite di Roche e l'ingresso atmosferico.

---

## 3. Fasi della Simulazione e Disgregazione Mareale

La simulazione è suddivisa in due regimi fisici consecutivi, collegati da un criterio geometrico-dinamico di rottura:

### Fase I — Avvicinamento e Transito nel Limite di Roche (Giugno – Luglio 1992)
Il nucleo cometario integro viene inizializzato alle effemeridi eliocentriche del **1° giugno 1992** in fase di avvicinamento a Giove. Ad ogni passo viene monitorata la distanza giovecentrica $d(t) = \|\mathbf{r}_{\text{SL9}}(t) - \mathbf{r}_{\text{Giove}}(t)\|$ rispetto al **limite di Roche fluido** di Giove:

$$d_{\text{Roche}} \approx 2.44\, R_{\text{Giove}} \left(\frac{\rho_{\text{Giove}}}{\rho_{\text{cometa}}}\right)^{1/3} \approx 2.44\, R_{\text{Giove}}$$

Al raggiungimento del perigiovio interno al limite di Roche (7 luglio 1992, $d_{\min} < d_{\text{Roche}}$), le forze di marea gioviane superano la coesione gravitazionale e strutturale del nucleo, innescando la frammentazione.

### Fase II — Dispersione Post-Rottura ("Collana di Perle") e Impatti (1992 – 1994)
All'istante del perigiovio il nucleo singolo viene sostituito da uno sciame di $N_f = 15$ frammenti puntiformi (trascurando l'autogravità reciproca post-rottura, poiché la sfera di Hill dei singoli frammenti a quella distanza è inferiore alle dimensioni fisiche dei nuclei stessi).

* **Parametrizzazione della rottura**: ai frammenti viene assegnata una piccola separazione spaziale iniziale lungo il versore tangente alla velocità relativa giovecentrica $\hat{\mathbf{t}} = \mathbf{v}_{\text{rel}} / \|\mathbf{v}_{\text{rel}}\|$ e una dispersione simmetrica di velocità $\Delta v \in [-0.25, +0.25]\text{ m/s}$, rappresentativa della velocità di fuga e della rotazione di un nucleo cometario chilometrico.
* **Amplificazione orbitale**: una variazione $\Delta v$ dell'ordine di frazioni di metro al secondo al perigiovio induce una leggera dispersione nei semiassi maggiori $a_k$ e, per la terza legge di Keplero, nei periodi orbitali $T_k$ dei singoli frammenti. Questa differenza si accumula lungo l'orbita biennale stirando lo sciame in una configurazione lineare (*"string of pearls"*).
* **Criterio d'impatto**: l'evoluzione prosegue fino all'ingresso di ciascun frammento negli strati superiori dell'atmosfera gioviana ($d_k(t) \le R_{\text{Giove}}$, con $R_{\text{Giove}} = 71\,492\text{ km}$ al livello di $1\text{ bar}$). All'impatto vengono registrati epoca UTC, vettore posizione giovecentrico, velocità relativa d'ingresso ($v_{\text{imp}} \approx 60\text{ km/s}$) ed energia cinetica dissipata $E_k = \frac{1}{2} m_k v_{\text{imp}}^2$, rimuovendo dinamicamente il frammento dall'integrazione successiva.