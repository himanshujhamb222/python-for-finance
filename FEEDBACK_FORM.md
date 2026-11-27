# Feedback Form — Python for Finance Workshop (LBSIM)

- **Live Google Form:** https://forms.gle/rSf1Tu5fVYh3tTe5A
- **QR Code Asset:** `slides/assets/feedback_qr.png`

## Form Header

- **Title:** Your Thoughts on the Python for Finance Workshop!
- **Description:** Thank you for joining the Python for Finance session at LBSIM. Share your quick feedback — it takes under 30 seconds.

---

## Questions (5 Total: 4 Rating + 1 Optional Text)

### 1. Overall Experience *(Required)*
- **Question:** How would you rate your overall experience of the Python for Finance workshop?
- **Type:** Linear scale (`1` to `5`)
- **Labels:** `1` = Poor · `5` = Excellent

### 2. Clarity of Concepts *(Required)*
- **Question:** How clearly were the Python and finance concepts explained?
- **Type:** Linear scale (`1` to `5`)
- **Labels:** `1` = Not clear · `5` = Very clear

### 3. Hands-On Notebooks & Case Studies *(Required)*
- **Question:** How effective were the hands-on notebooks and case studies (TCS ratios, DCF valuation, credit risk)?
- **Type:** Linear scale (`1` to `5`)
- **Labels:** `1` = Not helpful · `5` = Very helpful

### 4. Confidence & Interest *(Required)*
- **Question:** Did this workshop increase your confidence and interest in using Python for finance?
- **Type:** Linear scale (`1` to `5`)
- **Labels:** `1` = Not at all · `5` = Significantly

### 5. Most Useful Part / Suggestion *(Optional)*
- **Question:** Which part of the session did you find most useful (or one thing we could improve)?
- **Type:** Short answer / Paragraph

---

## One-Click Google Form Creation (Apps Script)

To generate this Google Form automatically in your Google account:

1. Open [script.new](https://script.new) while signed into your Google account.
2. Replace the default code with the script below and click **Run** (approve Google Forms permission when prompted).
3. Copy the **Edit URL** and **Share / QR URL** from the Execution Log at the bottom.

```javascript
function createFeedbackForm() {
  const form = FormApp.create('Python for Finance Workshop — Feedback');
  form.setTitle('Your Thoughts on the Python for Finance Workshop!');
  form.setDescription(
    'Thank you for joining the Python for Finance session at LBSIM. Share your quick feedback — it takes under 30 seconds.'
  );

  form.addScaleItem()
    .setTitle('How would you rate your overall experience of the Python for Finance workshop?')
    .setBounds(1, 5)
    .setLabels('Poor', 'Excellent')
    .setRequired(true);

  form.addScaleItem()
    .setTitle('How clearly were the Python and finance concepts explained?')
    .setBounds(1, 5)
    .setLabels('Not clear', 'Very clear')
    .setRequired(true);

  form.addScaleItem()
    .setTitle('How effective were the hands-on notebooks and case studies (TCS ratios, DCF valuation, credit risk)?')
    .setBounds(1, 5)
    .setLabels('Not helpful', 'Very helpful')
    .setRequired(true);

  form.addScaleItem()
    .setTitle('Did this workshop increase your confidence and interest in using Python for finance?')
    .setBounds(1, 5)
    .setLabels('Not at all', 'Significantly')
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle('Which part of the session did you find most useful (or one thing we could improve)?')
    .setRequired(false);

  Logger.log('Edit URL: ' + form.getEditUrl());
  Logger.log('Share / QR URL: ' + form.getPublishedUrl());
}
```
