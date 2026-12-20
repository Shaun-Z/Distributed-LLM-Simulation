import type { Term } from "./study";

/** Explanations of simulator terms that appear outside the study files. */
export const simulatorTerms: Record<string, Term> = {
  ttft: {
    term: "TTFT",
    name: "Time to first token",
    definition:
      "From the arrival of the request until its first token is back at the first stage.",
  },
  tpot: {
    term: "TPOT",
    name: "Time per output token",
    definition:
      "Average time between consecutive tokens after the first one, each counted when it is back at the first stage. 0.2 s means 5 tokens per second.",
  },
  makespan: {
    term: "Total run time",
    definition:
      "From the arrival of the first request until the last request has finished. Also called makespan.",
  },
  criticalPath: {
    term: "Critical path",
    definition:
      "The longest chain of steps found in this run in which each step had to wait for the one before it, for its data or for a device both needed. It explains this run only and is not a lower limit. Idle time (waiting for a request to arrive, for memory, or for shared bandwidth) is not part of the chain, so the chain can be shorter than the run.",
  },
  A: {
    term: "Model A",
    name: "Constant network, no sharing",
    definition:
      "A transfer reserves every link it uses, including during its fixed delay, and later ones wait. Link speeds never change.",
  },
  B: {
    term: "Model B",
    name: "Constant network, shared links",
    definition:
      "Transfers on the same link split its bandwidth, except on links set to send one transfer at a time; the run page lists those as “Links used by several transfers”. Link speeds never change.",
  },
  C: {
    term: "Model C",
    name: "Network changes on a fixed schedule",
    definition:
      "Link speeds or delays follow a given sequence over time. Nothing is random, so a repeat gives the same result. Whether transfers on the same link share it or wait for each other is another setting, listed on the run page as “Links used by several transfers”.",
  },
  D: {
    term: "Model D",
    name: "Network changes at random",
    definition:
      "Link speeds or delays follow a random sequence drawn from the seed before the run. One run is one sample, so a conclusion needs many seeds. Whether transfers on the same link share it or wait for each other is another setting, listed on the run page as “Links used by several transfers”.",
  },
  exclusive: {
    term: "exclusive",
    definition:
      "A transfer reserves every link it uses, including during its fixed delay, and later ones wait.",
  },
  fluid: {
    term: "fluid",
    definition:
      "Transfers on the same link split its bandwidth continuously (max-min fair), except on links that the hardware profile sets to one transfer at a time. A transfer's fixed delay does not occupy the link. Packets and TCP are not simulated.",
  },
  fifo: {
    term: "fifo",
    definition:
      "Of the steps that could start, the one that has been ready longest goes first.",
  },
  critical_rank: {
    term: "critical_rank",
    definition:
      "Of the steps that could start, the one with the longest chain of work after it goes first. With several requests in a pipeline it keeps them level with each other, so they queue at the same device instead of spreading out.",
  },
  memory_aware: {
    term: "memory_aware",
    definition:
      "Of the steps that could start, the one that will free the most memory goes first.",
  },
  serviceUtilization: {
    term: "Service utilization",
    definition:
      "Work actually served, divided by what the resource could have served in the whole run.",
  },
  slotReservation: {
    term: "Slot reservation",
    definition:
      "Share of the run in which a slot was taken, start-up included, whether or not work was being served.",
  },
  exclusiveGate: {
    term: "Exclusive gate",
    definition:
      "Share of the run in which one activity held this resource to itself, so anything else that needed it had to wait. This includes the activity's fixed start-up delay, when no work is flowing.",
  },
  publicHardware: {
    term: "Real products, public figures",
    definition:
      "The device speeds were worked out from published benchmarks and specifications of real products. The result is still simulated: nothing was measured for it, and some values, such as the network, are assumed.",
  },
  synthetic: {
    term: "Synthetic hardware",
    definition:
      "The speeds and delays of this hardware are assumed values. They were not measured on real devices.",
  },
};

/** What the assumptions that the simulator stores with each run mean, in plain words. */
export const plainAssumptions: Record<string, string> = {
  "Nonpreemptive fixed-duration kernels; exclusive kernel memory groups.":
    "A computing step is never interrupted, and how long it takes is fixed before it starts. While it runs, it has the memory bandwidth it needs to itself.",
  "Whole-tensor validity; explicit legal routes; aligned integer physical storage.":
    "A step can use data only after all of it has arrived, and data moves only over the links that were set up for it. Memory is counted in whole blocks.",
  "Conservative exclusive reservations include startup; transfer fluid sharing uses byte-rate weighted max-min.":
    "What is reserved for one activity stays reserved during its fixed start-up delay too, which makes the model conservative. Transfers that share a link split its bandwidth fairly; packets and TCP are not simulated.",
  "Transfers over fifo rates send one at a time, in the order their delay ends.":
    "Some links are set to send one transfer at a time instead: each transfer waits for its turn, in the order in which their fixed delays end.",
  "Kernel timings and hardware profiles require independent empirical calibration.":
    "The times of this run have not been checked against a real system. So the result is not a prediction for real hardware.",
};
