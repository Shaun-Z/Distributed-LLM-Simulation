import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Parameter } from "./NewExperiment";
import { Explained, Status, ErrorBox, Loading, Metric } from "./ui";
describe("observable result states", () => {
  it("distinguishes model failure from worker state", () => {
    render(
      <>
        <Status value="NO_PROGRESS" />
        <Status value="running" />
      </>,
    );
    expect(screen.getByText("NO_PROGRESS")).toHaveClass("warning");
    expect(screen.getByText("running")).toHaveClass("active");
  });
  it("surfaces diagnostics accessibly", () => {
    render(<ErrorBox error={new Error("NO_ROUTE at x")} />);
    expect(screen.getByRole("alert")).toHaveTextContent("NO_ROUTE at x");
  });
  it("explains a long wait instead of looking stuck", () => {
    vi.useFakeTimers();
    render(<Loading what="the stored runs" />);
    const state = screen.getByRole("status");
    expect(state).toHaveTextContent("Reading the stored runs…");
    expect(state).not.toHaveTextContent("Still working");
    act(() => vi.advanceTimersByTime(1000));
    expect(state).toHaveTextContent("Still working. The first visit");
    vi.useRealTimers();
  });
  it("explains a term once, also in the plural", () => {
    const { container } = render(
      <Explained
        text="Desktops and a desktop, but no Desktopping."
        terms={[{ term: "Desktop", definition: "A computer with a GPU." }]}
      />,
    );
    const marked = [...container.querySelectorAll(".term")];
    expect(marked.map((m) => m.firstChild?.textContent)).toEqual(["Desktops"]);
  });
  it("does not hide unavailable metrics", () => {
    render(<Metric label="LATENCY" value="N/A" />);
    expect(screen.getByText("N/A")).toBeVisible();
  });
});

it("leaves the weight width to dtype when the field is empty", () => {
  const change = vi.fn();
  const view = render(
    <Parameter name="weight_bits" value={null} onChange={change} />,
  );
  const field = screen.getByLabelText("Stored bits per weight");
  expect(field).toHaveValue(null);
  expect(field).toHaveAttribute("placeholder", "Same as dtype");
  fireEvent.change(field, { target: { value: "4.5" } });
  expect(change).toHaveBeenLastCalledWith(4.5);
  view.rerender(<Parameter name="weight_bits" value={4.5} onChange={change} />);
  fireEvent.change(field, { target: { value: "" } });
  expect(change).toHaveBeenLastCalledWith(null);
});

it.each(["head_dim", "expert_bits", "output_bits"])(
  "offers a number and no raw JSON for an empty %s",
  (name) => {
    const change = vi.fn();
    const { container } = render(
      <Parameter name={name} value={null} onChange={change} />,
    );
    const field = within(container).getByRole("spinbutton");
    fireEvent.change(field, { target: { value: "64" } });
    expect(change).toHaveBeenLastCalledWith(64);
  },
);
