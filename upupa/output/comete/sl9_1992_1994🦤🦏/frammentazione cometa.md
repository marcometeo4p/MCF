### 3. Frammentazione di SL9: meglio in codice o nei dati iniziali?

Dal punto di vista sia scientifico sia computazionale, è nettamente più corretto e interessante **farla in codice durante la simulazione**, piuttosto che mettere 20 frammenti già separati nei dati iniziali. Ecco perché:

* **Causalità fisica (il Limite di Roche):**
  Nella realtà, Shoemaker-Levy 9 era un unico corpo fino al 7 luglio 1992. Si è spezzata perché la sua traiettoria l'ha portata dentro il limite di Roche di Giove:

  $$d_{\text{Roche}} \approx 2.44\, R_{\text{Giove}} \left(\frac{\rho_{\text{Giove}}}{\rho_{\text{cometa}}}\right)^{1/3} \approx 2.44 \times 71\,492\text{ km} \approx 175\,000\text{ km}$$

  Far rilevare automaticamente al codice l'ingresso sotto questa soglia (`distanza_da(giove) < d_roche`) e innescare lì la rottura trasforma una condizione arbitraria in un vero modello fisico.

* **Spiega la "Collana di Perle" (amplificazione orbitale):**
  Se generi $N$ frammenti esattamente al perigiovio applicando minuscole perturbazioni di velocità ($\Delta v \sim 0.5\text{–}2\text{ m/s}$, pari alla velocità di fuga o rotazione di un nucleo cometario di qualche km), vedrai emergere un risultato classico della meccanica celeste. Una differenza di appena $1\text{ m/s}$ al perigiovio cambia leggermente il semiasse maggiore $a$ di ciascun frammento, generando una differenza di giorni nei periodi orbitali. Così i frammenti partono tutti insieme, si allungano in una fila perfettamente ordinata lungo l'orbita e colpiscono Giove uno dopo l'altro nell'arco di una settimana.

* **Pulizia ed efficienza numerica:**
  Prima del perigiovio i frammenti non esistono ancora: integrare 20 oggetti quasi sovrapposti per il primo mese moltiplicherebbe per 20 i tempi di calcolo e rischierebbe di far scattare falsi allarmi di collisione reciproca tra i frammenti stessi.

---

#### Cos'è in breve il Limite di Roche?

A livello concettuale, il **Limite di Roche** è la distanza minima a cui un corpo celeste (come una cometa o una luna), tenuto insieme solo dalla propria gravità, può avvicinarsi a un pianeta senza essere disintegrato dalle sue **forze di marea**.

Questo accade perché la gravità del pianeta tira molto più forte sul lato della cometa rivolto verso di esso rispetto al lato opposto:

$$F_{\text{marea}} \propto \frac{M_{\text{pianeta}} \cdot r_{\text{cometa}}}{d^3}$$

Quando questa differenza di attrazione supera l'autogravità della cometa ($F_{\text{grav}} \propto \frac{m_{\text{cometa}}}{r_{\text{cometa}}^2}$), il nucleo non riesce più a restare unito e si frantuma. Per un corpo fluido o poco coeso (come un aggregato di ghiaccio e polvere cometaria), questa soglia critica è data dalla formula:

$$d_{\text{Roche}} \approx 2.44\, R_{\text{pianeta}} \left(\frac{\rho_{\text{pianeta}}}{\rho_{\text{cometa}}}\right)^{1/3}$$

dove $R$ è il raggio del pianeta e $\rho$ indica la densità media dei due corpi.
