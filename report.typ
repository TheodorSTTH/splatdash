#import "report/template.typ": project

#show: project.with(
  title: "TODO: Report title",
  department: "TODO: Department",
  course: "TODO: Course Code - Course Name",
  authors: ("TODO: Author name",),
)

= Introduction <sec:intro>
TODO: Describe the problem, the motivation and the goal of the project.

= Background <sec:background>
TODO: Give the theory needed to follow the report, such as structure from motion @colmap and 3D Gaussian splatting @gaussian-splatting.

= Implementation <sec:implementation>
TODO: Describe the pipeline and the most important design choices.

// Replace the rect with image("report/report_picture/<screenshot>.png", width: 100%).
#figure(
  rect(width: 100%, height: 5cm, stroke: 0.5pt + gray)[
    #align(center + horizon)[TODO: Screenshot]
  ],
  caption: [TODO: Figure caption.],
) <fig:example>

= Results <sec:results>
TODO: Present the results and refer to figures such as @fig:example.

= Discussion <sec:discussion>
TODO: Interpret the results and describe limitations and possible improvements.

= Conclusion <sec:conclusion>
TODO: Summarise what was achieved.

#bibliography("report/refs.bib", title: "References", style: "ieee")
