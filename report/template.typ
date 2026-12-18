// Typst replica of NTNU's LaTeX project report template.

#let project(
  title: "",
  department: "",
  course: "",
  authors: (),
  date: datetime.today(),
  body,
) = {
  set document(title: title, author: authors)
  set text(font: "New Computer Modern", size: 10pt, lang: "en")
  set par(justify: true, leading: 0.517em, spacing: 0.8em)

  // Cover page
  page(
    paper: "a4",
    margin: (x: 85.04pt, top: 99.8pt, bottom: 98.4pt),
    align(center)[
      #set par(spacing: 0pt)
      #set block(spacing: 0pt)
      #image("report_picture/ntnu-logo.png", width: 6cm)
      #v(28.5pt)
      #text(size: 17.28pt, smallcaps(department))
      #v(44.7pt)
      #text(size: 14.4pt, smallcaps(course))
      #v(37.4pt)
      #line(length: 100%, stroke: 1.4pt)
      #v(13.1pt)
      #text(size: 20.74pt, weight: "bold", title)
      #v(22.5pt)
      #line(length: 100%, stroke: 1.4pt)
      #v(49pt)
      #set text(size: 12pt)
      #emph(if authors.len() > 1 [Authors:] else [Author:]) \
      #authors.join(linebreak())
      #v(1fr)
      #date.display("[month repr:long], [year]")
    ],
  )

  // Remaining pages
  set page(
    paper: "a4",
    margin: (x: 85.04pt, top: 59.1pt, bottom: 85.04pt),
    numbering: "i",
    header: place(top, dy: 34.3pt, line(length: 100%, stroke: 0.429pt)),
    footer-descent: 14.35pt,
    footer: context {
      line(length: 100%, stroke: 0.429pt)
      v(-2.7pt)
      align(center, counter(page).display())
    },
  )

  set heading(numbering: "1.1")
  show heading: it => {
    let size = (14.346pt, 11.955pt, 10pt).at(calc.min(it.level, 3) - 1)
    set text(size: size, weight: "bold")
    set par(justify: false)
    block(above: 31pt, below: 12pt, sticky: true, {
      if it.numbering != none {
        counter(heading).display(it.numbering)
        h(16pt)
      }
      it.body
    })
  }

  show figure.where(kind: table): set figure.caption(position: top)

  // Front matter
  counter(page).update(1)
  {
    show outline.entry.where(level: 1): set block(above: 23pt)
    show outline.entry.where(level: 1): set text(weight: "bold")
    show outline.entry.where(level: 1): set outline.entry(fill: none)
    show outline.entry.where(level: 1): it => link(
      it.element.location(),
      it.indented(it.prefix(), it.inner(), gap: 9.2pt),
    )
    outline(title: [Contents])
  }
  heading(numbering: none)[List of Figures]
  outline(title: none, target: figure.where(kind: image))
  heading(numbering: none)[List of Tables]
  outline(title: none, target: figure.where(kind: table))

  // Main matter
  set page(numbering: "1")
  counter(page).update(1)
  body
}
