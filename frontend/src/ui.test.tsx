import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { Parameter } from "./NewExperiment";
import { Status, ErrorBox, Metric } from "./ui";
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
